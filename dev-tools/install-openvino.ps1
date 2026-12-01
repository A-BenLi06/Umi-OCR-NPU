#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string] $AppDirectory,
    [switch] $WithCuda
)

$ErrorActionPreference = 'Stop'
if (-not $IsWindows -or [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') {
    throw 'The PaddleOCR OpenVINO plugin requires 64-bit x86 Windows.'
}

$app = (Resolve-Path -LiteralPath $AppDirectory).Path
$data = Join-Path $app 'UmiOCR-data'
if (-not (Test-Path -LiteralPath (Join-Path $data 'main.py') -PathType Leaf)) {
    throw "No Umi-OCR installation found at '$app'. Pass the directory containing UmiOCR-data."
}

$uv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
if (-not $uv) {
    throw 'Install uv and make it available on PATH before running this script.'
}
$pluginName = 'win_x64_PaddleOCR-OpenVINO'
$source = Join-Path $PSScriptRoot "../UmiOCR-data/plugins/$pluginName" | Resolve-Path
$target = Join-Path $data "plugins/$pluginName"

function Install-Runtime {
    param([string] $EnvironmentName, [string] $RequirementsName)

    $environment = Join-Path $target $EnvironmentName
    $python = Join-Path $environment 'Scripts/python.exe'
    $requirements = Join-Path $source.Path $RequirementsName

    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        & $uv.Source venv --python 3.13 $environment | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Could not create the Python environment '$EnvironmentName'." }
    }
    & $uv.Source pip install --python $python --requirement $requirements | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Could not install the runtime from '$RequirementsName'." }
    return $python
}

New-Item -ItemType Directory -Path $target -Force | Out-Null
$python = Install-Runtime '.venv' 'requirements.txt'
& $python -I -c "import openvino, onnxruntime; print('OpenVINO devices: ' + ', '.join(openvino.Core().available_devices)); print('ONNX Runtime providers: ' + ', '.join(onnxruntime.get_available_providers()))"
if ($LASTEXITCODE -ne 0) { throw 'Could not initialize the OpenVINO or DirectML runtime.' }

if ($source.Path -ne (Resolve-Path -LiteralPath $target).Path) {
    foreach ($file in 'worker.py', 'api.py', 'i18n.csv', 'requirements.txt', 'requirements-models.txt', 'requirements-cuda.txt', '__init__.py') {
        Copy-Item -LiteralPath (Join-Path $source.Path $file) -Destination $target
    }
}

if ($WithCuda) {
    # The CUDA and DirectML wheels supply different builds of the same Python package.
    $cudaPython = Install-Runtime '.venv-cuda' 'requirements-cuda.txt'
    & $cudaPython -I -c "import onnxruntime; print('CUDA runtime providers: ' + ', '.join(onnxruntime.get_available_providers()))"
    if ($LASTEXITCODE -ne 0) { throw 'Could not initialize the installed ONNX Runtime CUDA package.' }
}

Write-Output 'Restart Umi-OCR and select PaddleOCR (OpenVINO) in Global Settings.'
