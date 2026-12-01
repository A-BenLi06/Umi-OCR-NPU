"""Run the PP-OCR pipeline on the selected inference backend."""

import base64
import io
import json
import sys
from functools import lru_cache, partial
from pathlib import Path

try:
    import cv2
    import numpy as np
    import rapidocr
    from PIL import Image, ImageOps
    from rapidocr.ch_ppocr_det import TextDetector
    from rapidocr.ch_ppocr_det.utils import DBPostProcess
    from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode
    from rapidocr.utils.load_image import LoadImage
    from rapidocr.utils.process_img import get_rotate_crop_image
except (ImportError, OSError) as error:
    if __name__ != "__main__":
        raise
    print(json.dumps({"code": 902, "data": str(error)}), flush=True)
    sys.exit(1)

DETECTOR_STRIDE = 32
SHAPE_STEP = 320
MAX_LINE_WIDTH = 1280
CLASSIFIER_SIZE = (192, 48)
MIN_TEXT_SCORE = 0.5
ANGLE_SCORE = 0.9
ONNX_PROVIDERS = {"CUDA": "CUDAExecutionProvider", "DIRECTML": "DmlExecutionProvider"}


def round_up(size, step):
    return (size + step - 1) // step * step


def line_input(image, size):
    width, height = size
    content_width = min(width, scaled_line_width(image, height))
    resized = cv2.resize(image, (content_width, height))
    tensor = np.zeros((1, 3, height, width), dtype=np.float32)
    tensor[0, :, :, :content_width] = resized.transpose(2, 0, 1) / 127.5 - 1
    return tensor, content_width


def scaled_line_width(image, height):
    image_height, image_width = image.shape[:2]
    return (image_width * height + image_height - 1) // image_height


class OpenVINOModel:
    def __init__(self, core, device, path):
        self.core = core
        self.device = device
        self.model = core.read_model(path)
        self.request_for = lru_cache(maxsize=4)(self.compile)

    def compile(self, shape):
        model = self.model
        if shape is not None:
            model = model.clone()
            model.reshape(shape)
        compiled = self.core.compile_model(model, self.device)
        if self.device in ("NPU", "GPU"):
            devices = compiled.get_property("EXECUTION_DEVICES")
            if not devices or any(device.split(".")[0] != self.device for device in devices):
                raise RuntimeError(f"Expected OpenVINO {self.device} execution, got {devices}.")
        return compiled.create_infer_request()

    def __call__(self, tensor):
        shape = tensor.shape if self.device == "NPU" else None
        return self.request_for(shape).infer(tensor)[0]

    def input_height(self):
        return self.model.input().partial_shape[2].get_length()

    def characters(self):
        return self.model.get_rt_info(["framework", "character"]).value.splitlines()


class ONNXModel:
    def __init__(self, ort, options, provider, adapter_index, path):
        providers = [(provider, {"device_id": adapter_index})]
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(
                f"{provider} could not start on adapter {adapter_index} for {path.name}. "
                "Check the GPU driver, runtime dependencies, and adapter index."
            )
        # Prevent a failed GPU inference from being silently retried on a CPU-only session.
        self.session.disable_fallback()
        self.input = self.session.get_inputs()[0]

    def __call__(self, tensor):
        return self.session.run(None, {self.input.name: tensor})[0]

    def input_height(self):
        return self.input.shape[2]

    def characters(self):
        return self.session.get_modelmeta().custom_metadata_map["character"].splitlines()


def openvino_loader(device):
    import openvino as ov

    core = ov.Core()
    devices = core.available_devices
    if not any(available.split(".")[0] == device for available in devices):
        available = ", ".join(devices) or "none"
        raise RuntimeError(
            f"OpenVINO device {device} is unavailable (detected: {available}). "
            "Check the Intel device driver or choose another OCR device."
        )
    if device in ("NPU", "GPU"):
        core.set_property({"CACHE_DIR": str(Path(__file__).with_name("model-cache"))})
    return partial(OpenVINOModel, core, device), core.get_property(device, "FULL_DEVICE_NAME")


def onnx_loader(device, adapter_index):
    import onnxruntime as ort

    provider = ONNX_PROVIDERS[device]
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"ONNX Runtime has no {provider}. Reinstall the PaddleOCR runtime.")
    options = ort.SessionOptions()
    if device == "DIRECTML":
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    else:
        ort.preload_dlls()
    load_model = partial(ONNXModel, ort, options, provider, adapter_index)
    return load_model, f"{provider}, adapter {adapter_index}"


class PaddleOCR:
    def __init__(self, device, adapter_index=0):
        if device in ONNX_PROVIDERS:
            load_model, self.device_name = onnx_loader(device, adapter_index)
        else:
            load_model, self.device_name = openvino_loader(device)
        models = Path(rapidocr.__file__).parent / "models"
        self.detect = load_model(models / "PP-OCRv6_det_small.onnx")
        self.recognize = load_model(models / "PP-OCRv6_rec_small.onnx")
        self.classify = load_model(models / "ch_ppocr_mobile_v2.0_cls_mobile.onnx")
        # The exported model carries the ordered vocabulary for its CTC output.
        self.decode = CTCLabelDecode(character=self.recognize.characters())
        self.postprocess = DBPostProcess(box_thresh=0.5, unclip_ratio=1.6, use_dilation=True)
        self.load_image = LoadImage()
        self.line_height = self.recognize.input_height()

    def detect_boxes(self, image, side_limit):
        height, width = image.shape[:2]
        scale = min(1, side_limit / max(height, width))
        det_height, det_width = (
            DETECTOR_STRIDE * max(1, round(side * scale / DETECTOR_STRIDE))
            for side in (height, width)
        )
        resized = cv2.resize(image, (det_width, det_height))
        # Use a bounded set of NPU shapes and remove padding before mapping boxes.
        tensor = np.ones(
            (1, 3, round_up(det_height, SHAPE_STEP), round_up(det_width, SHAPE_STEP)),
            dtype=np.float32,
        )
        tensor[0, :, :det_height, :det_width] = resized.transpose(2, 0, 1) / 127.5 - 1
        maps = self.detect(tensor)[:, :, :det_height, :det_width]
        boxes, _ = self.postprocess(maps, (height, width))
        return TextDetector.sorted_boxes(boxes)

    def recognize_line(self, image):
        target_width = min(
            MAX_LINE_WIDTH, round_up(scaled_line_width(image, self.line_height), SHAPE_STEP)
        )
        tensor, content_width = line_input(image, (target_width, self.line_height))
        predictions = self.recognize(tensor)
        steps = (predictions.shape[1] * content_width + target_width - 1) // target_width
        # Allow one additional time step for characters touching the right edge.
        lines, _ = self.decode(predictions[:, : steps + 1])
        return lines[0]

    def run(self, request):
        if "path" in request:
            source = Path(request["path"])
        else:
            value = request["base64"]
            if value.startswith("data:image/"):
                header, separator, value = value.partition(",")
                if not separator or not header.endswith(";base64"):
                    raise ValueError("Expected a base64 image data URL.")
            source = io.BytesIO(base64.b64decode("".join(value.split()), validate=True))

        with Image.open(source) as original:
            oriented = ImageOps.exif_transpose(original)
            mode = "RGBA" if "A" in oriented.getbands() or "transparency" in oriented.info else "RGB"
            image = self.load_image(oriented.convert(mode))

        results = []
        for box in self.detect_boxes(image, request["limit_side_len"]):
            crop = get_rotate_crop_image(image, box.copy())
            if request["cls"]:
                tensor, _ = line_input(crop, CLASSIFIER_SIZE)
                scores = self.classify(tensor)[0]
                if scores[1] > ANGLE_SCORE and scores[1] > scores[0]:
                    crop = cv2.rotate(crop, cv2.ROTATE_180)
            text, score = self.recognize_line(crop)
            if text.strip() and score >= MIN_TEXT_SCORE:
                results.append({
                    "box": box.astype(int).tolist(),
                    "text": text,
                    "score": float(score),
                })
        return {"code": 100, "data": results} if results else {"code": 101, "data": ""}


def main():
    # Keep library messages off the protocol channel.
    output = sys.stdout
    sys.stdout = sys.stderr

    def reply(data):
        print(json.dumps(data), file=output, flush=True)

    try:
        engine = PaddleOCR(sys.argv[1], int(sys.argv[2]))
    except Exception as error:
        reply({"code": 902, "data": str(error)})
        return 1
    reply({"device": engine.device_name})

    for line in sys.stdin:
        try:
            reply(engine.run(json.loads(line)))
        except Exception as error:
            reply({"code": 902, "data": f"[Error] PaddleOCR: {error}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
