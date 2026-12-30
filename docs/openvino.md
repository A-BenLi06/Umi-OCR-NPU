# PaddleOCR hardware acceleration on Windows

This optional Windows x64 plugin runs the same PP-OCRv6 small detection and recognition models across OpenVINO and ONNX Runtime. A single recognition model supports Chinese (Simplified and Traditional), English, Japanese, and several other Latin-script languages. The plugin supports Umi-OCR's screenshot, batch image, and document workflows. [PP-OCRv6 model documentation](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html)

## Offline edition

Extract the [Windows x64 ZIP](https://github.com/A-BenLi06/Umi-OCR-NPU/releases/latest/download/Umi-OCR-NPU-offline-win-x64.zip) to a writable folder. Open `Umi-OCR.exe`, select **PaddleOCR (OpenVINO)** in Global Settings, choose the inference device and apply the changes. The first run may take longer while OpenVINO compiles and caches the models.

![PaddleOCR engine settings](paddleocr-settings.png)

For CUDA, close the app and extract the [CUDA add-on](https://github.com/A-BenLi06/Umi-OCR-NPU/releases/latest/download/Umi-OCR-NPU-CUDA-win-x64.zip) into the same parent folder. Merge the two `Umi-OCR-NPU` folders. The CUDA runtime shares the main package's models. Keep both runtime folders together. Hardware drivers are separate.

## Install from source

1. Extract a Windows x64 Umi-OCR release, such as the RapidOCR archive in this repository. Close Umi-OCR if it's running.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). In PowerShell 7, run the installer from the repository root and pass the directory containing `Umi-OCR.exe`.

   ```powershell
   ./dev-tools/install-openvino.ps1 -AppDirectory 'C:\Apps\Umi-OCR'
   ```

   Setup installs OpenVINO, ONNX Runtime with DirectML, and the models. Add `-WithCuda` on an NVIDIA system to also install ONNX Runtime CUDA and its CUDA 12/cuDNN 9 libraries in a separate environment. CUDA requires a compatible NVIDIA driver. Image recognition runs offline after setup. [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

3. Open Umi-OCR. Go to **Global Settings → Text Recognition → Current Interface**, select **PaddleOCR (OpenVINO)**, choose an **Inference device**, and click **Apply Modifications**.

## Inference devices

| Setting | Hardware and runtime |
| --- | --- |
| **Intel NPU** | OpenVINO on supported Intel Core Ultra processors with an NPU driver. Intel documents Windows 10 22H2 support for basic driver functionality only. [Intel NPU driver](https://www.intel.com/content/www/us/en/download/794734/intel-npu-driver-windows.html) · [Windows 10 driver limits](https://downloadmirror.intel.com/872763/NPU_Win_Release_Notes_v32.0.100.4512.pdf#page=1) |
| **Intel GPU (OpenVINO)** | OpenVINO on a supported Intel integrated or discrete GPU. OpenVINO selects the Intel integrated GPU when it is present. [OpenVINO GPU documentation](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html) |
| **NVIDIA GPU (CUDA)** | ONNX Runtime CUDA on a CUDA-capable NVIDIA GPU. Requires `-WithCuda` during setup. |
| **DirectX 12 GPU (DirectML)** | ONNX Runtime DirectML on a DirectX 12 GPU, including compatible AMD Radeon, Intel, and NVIDIA devices. This option is available on Windows 10 and Windows 11. [DirectML requirements](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) |
| **CPU** | OpenVINO on the CPU. |

**CUDA / DirectML adapter index** starts at zero. For DirectML, index 0 is the default DirectX adapter. Choose the corresponding index if the machine has multiple GPUs. ONNX Runtime can execute individual graph operations on the CPU, and the plugin reports an error if the selected GPU provider fails to initialize. [DirectML adapter selection](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) · [ONNX Runtime graph assignment](https://github.com/microsoft/onnxruntime/blob/main/include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h)

## Recognition options

- **Correct text orientation** enables the optional 0°/180° classifier for detected text lines.
- **Maximum image side for text detection** defaults to 960 pixels. Try 1280 for small print in a larger image. The returned boxes use the original image coordinates.
- OpenVINO caches compiled NPU and Intel GPU models in the plugin directory. The first run may take longer while OpenVINO compiles the models.
