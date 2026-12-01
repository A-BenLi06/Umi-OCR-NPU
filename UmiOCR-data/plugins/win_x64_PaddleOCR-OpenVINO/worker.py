"""Run PaddleOCR models with OpenVINO in an isolated worker process."""

import base64
import io
import json
import sys
from functools import lru_cache
from pathlib import Path

try:
    import cv2
    import numpy as np
    import openvino as ov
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


class Model:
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
        if self.device == "NPU":
            devices = compiled.get_property("EXECUTION_DEVICES")
            if not devices or any(device.split(".")[0] != "NPU" for device in devices):
                raise RuntimeError(f"Expected Intel NPU execution, got {devices}.")
        return compiled.create_infer_request()

    def __call__(self, tensor):
        shape = tensor.shape if self.device == "NPU" else None
        return self.request_for(shape).infer(tensor)[0]


class PaddleOCR:
    def __init__(self, device):
        core = ov.Core()
        devices = core.available_devices
        if device not in devices:
            available = ", ".join(devices) or "none"
            raise RuntimeError(
                f"OpenVINO device {device} is unavailable (detected: {available}). "
                "Check the Intel NPU driver or select CPU in the OCR settings."
            )
        self.device_name = core.get_property(device, "FULL_DEVICE_NAME")
        if device == "NPU":
            core.set_property({"CACHE_DIR": str(Path(__file__).with_name("model-cache"))})
        models = Path(rapidocr.__file__).parent / "models"
        self.detect = Model(core, device, models / "PP-OCRv6_det_small.onnx")
        self.recognize = Model(core, device, models / "PP-OCRv6_rec_small.onnx")
        self.classify = Model(core, device, models / "ch_ppocr_mobile_v2.0_cls_mobile.onnx")
        # The exported model carries the ordered vocabulary for its CTC output.
        characters = self.recognize.model.get_rt_info(["framework", "character"])
        self.decode = CTCLabelDecode(character=characters.value.splitlines())
        self.postprocess = DBPostProcess(box_thresh=0.5, unclip_ratio=1.6, use_dilation=True)
        self.load_image = LoadImage()
        self.line_height = self.recognize.model.input().partial_shape[2].get_length()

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
        engine = PaddleOCR(sys.argv[1])
    except Exception as error:
        reply({"code": 902, "data": str(error)})
        return 1
    reply({"device": engine.device_name})

    for line in sys.stdin:
        try:
            reply(engine.run(json.loads(line)))
        except Exception as error:
            reply({"code": 902, "data": f"[Error] PaddleOCR OpenVINO: {error}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
