$ErrorActionPreference = 'Stop'
$assets = Join-Path $PSScriptRoot 'assets'
New-Item -ItemType Directory -Force $assets | Out-Null
$model = Join-Path $PSScriptRoot '../checkpoints/blick_nano_v1.0.1_int8.onnx'
if (!(Test-Path $model)) {
    $model = Join-Path $assets 'download.onnx'
    Invoke-WebRequest 'https://huggingface.co/DawnlightLabs/blick-nano/resolve/main/blick_nano_v1.0.1_int8.onnx' -OutFile $model
}
if ((Get-FileHash $model).Hash -ne 'A614A319476B61C6D64FC08BD36E10246B18928A56ED16685E8AB407F2BB1485') { throw 'Unexpected checkpoint hash' }
Copy-Item -LiteralPath $model -Destination (Join-Path $assets 'nano.onnx')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../site/public/proof/source.mp4') -Destination (Join-Path $assets 'sample.mp4')
