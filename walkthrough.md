# Walkthrough

## 2026-12-01T20:49:00+08:00 (UTC+08:00)

- Added Intel GPU through OpenVINO, NVIDIA CUDA through ONNX Runtime, and DirectX 12 GPU acceleration through DirectML for AMD and other compatible Windows GPUs. All modes share the PP-OCRv6 models, preprocessing, text decoding, and Umi-OCR result format.
- Added a zero-based adapter index for CUDA and DirectML, localized the device labels, and checked provider initialization before accepting a GPU session. ONNX Runtime can assign individual graph operations to the CPU. The worker does not retry a failed GPU session as a CPU-only session.
- Bundled DirectML in the default installer and made CUDA opt-in with `-WithCuda`. The CUDA worker uses a separate environment because the DirectML and CUDA distributions both install the `onnxruntime` package.
- Verified Intel Arc 130T through OpenVINO and DirectML using the installed portable plugin. Both recognized a rotated English and Traditional Chinese image. DirectML profiling confirmed GPU execution in all three model stages, with two recognition nodes on the CPU. Verified CPU and NPU recognition, blank and invalid image handling, and rejection of an invalid DirectML adapter.
- Verified CUDA dependency resolution and the initialization error on the local Intel-only system. NVIDIA CUDA and AMD Radeon hardware execution require testing on those devices.
- Updated and restarted the local portable app with its saved Simplified Chinese settings. Its HTTP OCR endpoint returned the expected result on Intel NPU.

## 2026-12-01T19:06:57+08:00 (UTC+08:00)

- Added a PaddleOCR OpenVINO plugin through Umi-OCR's existing plugin loader and OCR API. The plugin runs PP-OCRv6 small detection and multilingual recognition, plus optional text-line orientation classification.
- Kept the modern OpenVINO runtime in a separate Python worker because the portable app embeds Python 3.8. The PowerShell installer provisions the worker and its models in the target app's plugin directory.
- Selected Intel NPU explicitly by default and added CPU as a selectable device. The NPU uses bounded static input shapes and a compiled model cache. The detector's output is cropped before mapping boxes to original image coordinates.
- Verified on Windows 11 Pro build 26300 with a Core Ultra 5 225H and Intel AI Boost driver 32.0.100.5540. All three model stages compiled and ran on `NPU.0`. Tested CPU execution, Unicode paths, byte and Base64 inputs, blank and malformed images, upside-down text, and worker restart.
- Tested English and Traditional Chinese through the running portable app's HTTP and command-line entry points. Exported a searchable PDF and extracted the expected text from its text layer. The CLI test used Python UTF-8 mode because the bundled CLI's legacy Windows code page could not print the multilingual result.
- Documented setup and Intel's Windows 10 driver limitation. The test machine reported Windows 11, so Windows 10 NPU execution was outside the available verification environment.

## 2026-12-30 15:58:37 +08:00 — v2.1.5-npu.1

Package the clean RapidOCR 2.1.5 distribution with the tracked acceleration plugin, setup script and guide. Install dependencies on the destination machine because development virtual environments contain machine-specific paths. Exclude local preferences and caches. Publish a Windows x64 ZIP with SHA-256 on GitHub.
