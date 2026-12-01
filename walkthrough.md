# Walkthrough

## 2026-12-01T19:06:57+08:00 (UTC+08:00)

- Added a PaddleOCR OpenVINO plugin through Umi-OCR's existing plugin loader and OCR API. The plugin runs PP-OCRv6 small detection and multilingual recognition, plus optional text-line orientation classification.
- Kept the modern OpenVINO runtime in a separate Python worker because the portable app embeds Python 3.8. The PowerShell installer provisions the worker and its models in the target app's plugin directory.
- Selected Intel NPU explicitly by default and added CPU as a selectable device. The NPU uses bounded static input shapes and a compiled model cache. The detector's output is cropped before mapping boxes to original image coordinates.
- Verified on Windows 11 Pro build 26300 with a Core Ultra 5 225H and Intel AI Boost driver 32.0.100.5540. All three model stages compiled and ran on `NPU.0`. Tested CPU execution, Unicode paths, byte and Base64 inputs, blank and malformed images, upside-down text, and worker restart.
- Tested English and Traditional Chinese through the running portable app's HTTP and command-line entry points. Exported a searchable PDF and extracted the expected text from its text layer. The CLI test used Python UTF-8 mode because the bundled CLI's legacy Windows code page could not print the multilingual result.
- Documented setup and Intel's Windows 10 driver limitation. The test machine reported Windows 11, so Windows 10 NPU execution was outside the available verification environment.
