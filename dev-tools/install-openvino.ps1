#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string] $AppDirectory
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
$environment = Join-Path $target '.venv'
$python = Join-Path $environment 'Scripts/python.exe'
$requirements = Join-Path $source.Path 'requirements.txt'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    New-Item -ItemType Directory -Path $target -Force | Out-Null
    & $uv.Source venv --python 3.13 $environment
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the OpenVINO Python environment.' }
}

& $uv.Source pip install --python $python --requirement $requirements
if ($LASTEXITCODE -ne 0) { throw 'Could not install the OpenVINO runtime or OCR models.' }

& $python -I -c "import openvino; print('OpenVINO devices: ' + ', '.join(openvino.Core().available_devices))"
if ($LASTEXITCODE -ne 0) { throw 'Could not initialize the installed OpenVINO runtime.' }

if ($source.Path -ne (Resolve-Path -LiteralPath $target).Path) {
    foreach ($file in 'worker.py', 'api.py', 'i18n.csv', 'requirements.txt', '__init__.py') {
        Copy-Item -LiteralPath (Join-Path $source.Path $file) -Destination $target
    }
}

Write-Output 'Restart Umi-OCR and select PaddleOCR (OpenVINO) in Global Settings.'
