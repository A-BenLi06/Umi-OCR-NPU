"""Adapt Umi-OCR's plugin API to a worker with its own Python runtime."""

import atexit
import json
import os
import subprocess
from base64 import b64encode
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

from umi_log import logger

PLUGIN_DIR = Path(__file__).resolve().parent
DEVICES = {"NPU": "Intel NPU", "CPU": "CPU"}
DEFAULT_DEVICE = "NPU"
SIDE_LIMITS = (640, 960, 1280)
DEFAULT_SIDE_LIMIT = 960
WORKER_TIMEOUT_SECONDS = 120


def read_replies(stream, replies):
    try:
        for line in stream:
            replies.put(line)
    finally:
        replies.put(None)


class Api:
    def __init__(self, global_options):
        self.device = global_options.get("device", DEFAULT_DEVICE)
        if self.device not in DEVICES:
            raise ValueError(f"Unsupported OpenVINO device: {self.device!r}")
        self.python = PLUGIN_DIR / ".venv" / "Scripts" / "python.exe"
        if not self.python.is_file():
            raise RuntimeError("Install the PaddleOCR OpenVINO runtime with install-openvino.ps1.")
        self.process = None
        self.options = {}

    def start(self, options):
        limit = options.get("limit_side_len", DEFAULT_SIDE_LIMIT)
        cls = options.get("cls", False)
        if limit not in SIDE_LIMITS or not isinstance(cls, bool):
            return "[Error] Invalid PaddleOCR image limit or orientation setting."
        self.options = {"limit_side_len": int(limit), "cls": cls}
        if self.process is not None and self.process.poll() is None:
            return ""
        self.stop()

        try:
            self.process = subprocess.Popen(
                [str(self.python), "-I", "-u", str(PLUGIN_DIR / "worker.py"), self.device],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                encoding="utf-8",
                bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self.replies = Queue()
            self.reader = Thread(
                target=read_replies,
                args=(self.process.stdout, self.replies),
                daemon=True,
            )
            self.reader.start()
            reply = self._receive()
            if "device" not in reply:
                raise RuntimeError(reply["data"])
            logger.info(f"PaddleOCR OpenVINO device: {self.device} ({reply['device']})")
        except (OSError, RuntimeError, ValueError) as error:
            self.stop()
            return f"[Error] PaddleOCR OpenVINO startup failed: {error}"
        atexit.register(self.stop)
        return ""

    def stop(self):
        if self.process is None:
            return
        process, self.process = self.process, None
        if process.poll() is None:
            process.kill()
        process.wait()
        try:
            process.stdin.close()
        except OSError:
            pass
        if self.reader.is_alive():
            self.reader.join()
        process.stdout.close()
        atexit.unregister(self.stop)

    def _receive(self):
        try:
            line = self.replies.get(timeout=WORKER_TIMEOUT_SECONDS)
        except Empty as error:
            raise RuntimeError("The OpenVINO worker timed out.") from error
        if line is None:
            raise RuntimeError("The OpenVINO worker exited unexpectedly.")
        return json.loads(line)

    def _run(self, image):
        if self.process is None:
            return {"code": 901, "data": "[Error] The OpenVINO worker is unavailable."}
        try:
            request = json.dumps({**self.options, **image})
            self.process.stdin.write(request + "\n")
            self.process.stdin.flush()
            return self._receive()
        except (OSError, RuntimeError, ValueError) as error:
            self.stop()
            return {"code": 901, "data": f"[Error] PaddleOCR OpenVINO: {error}"}

    def runPath(self, image_path):
        return self._run({"path": os.fspath(image_path)})

    def runBytes(self, image_bytes):
        return self.runBase64(b64encode(image_bytes).decode("ascii"))

    def runBase64(self, image_base64):
        return self._run({"base64": image_base64})
