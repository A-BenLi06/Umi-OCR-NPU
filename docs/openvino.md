# PaddleOCR on Intel NPU with OpenVINO

This optional Windows x64 plugin runs PP-OCRv6 small detection and recognition models through OpenVINO. A single recognition model supports Chinese (Simplified and Traditional), English, Japanese, and several other Latin-script languages. The plugin supports Umi-OCR's screenshot, batch image, and document workflows. [PP-OCRv6 model documentation](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html)

## Install

1. Extract a Windows x64 Umi-OCR release, such as the RapidOCR archive in this repository. Close Umi-OCR if it's running.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). In PowerShell 7, run the installer from the repository root and pass the directory containing `Umi-OCR.exe`.

   ```powershell
   ./dev-tools/install-openvino.ps1 -AppDirectory 'C:\Apps\Umi-OCR'
   ```

   Setup downloads an isolated Python environment, OpenVINO, and a RapidOCR package containing the models. Image recognition runs offline after setup.

3. Open Umi-OCR. Go to **Global Settings → Text Recognition → Current Interface**, select **PaddleOCR (OpenVINO)**, set **Inference device** to **Intel NPU**, and click **Apply Modifications**.

Intel NPU inference requires a supported Intel Core Ultra processor, an Intel NPU driver, and a Windows version the driver supports for inference. Intel documents Windows 10 22H2 support for basic driver functionality only. Choose **CPU** if OpenVINO cannot use the NPU. The plugin reports a failure when Intel NPU is selected and inference cannot run on that device. [Intel NPU driver](https://www.intel.com/content/www/us/en/download/794734/intel-npu-driver-windows.html) · [Windows 10 driver limits](https://downloadmirror.intel.com/872763/NPU_Win_Release_Notes_v32.0.100.4512.pdf#page=1)

## Recognition options

- **Correct text orientation** enables the optional 0°/180° classifier for detected text lines.
- **Maximum image side for text detection** defaults to 960 pixels. Try 1280 for small print in a larger image. The returned boxes use the original image coordinates.
- The first recognition at a new input shape may take longer while OpenVINO compiles the model. Compiled NPU models are cached in the plugin directory for later runs.
