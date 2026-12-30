"""Run with the extracted plugin's runtime/python.exe -I and a device name."""
import argparse
import runpy
import sys
from pathlib import Path


def reject_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError(f"Network access during offline OCR: {event}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["NPU", "GPU", "CPU", "DIRECTML", "CUDA"])
    parser.add_argument("image", type=Path)
    parser.add_argument("expected", nargs="+", help="Expected recognized lines")
    args = parser.parse_args()
    sys.addaudithook(reject_network)
    plugin = Path(sys.executable).resolve().parent.parent
    engine = runpy.run_path(str(plugin / "worker.py"))["PaddleOCR"](args.device, 0)
    result = engine.run({"path": str(args.image.resolve()), "limit_side_len": 960, "cls": True})
    if result["code"] != 100:
        raise RuntimeError(result)
    missing = set(args.expected) - {line["text"] for line in result["data"]}
    if missing:
        raise RuntimeError(f"Missing lines: {missing!r}")
    print(f"Passed on {engine.device_name}")


if __name__ == "__main__":
    main()
