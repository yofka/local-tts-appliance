#!/usr/bin/env pwsh
# Convert a Hugging Face Qwen3-TTS-12Hz PyTorch checkpoint to Alibaba MNN 3.6.2 format
# (supporting 4bit / 8bit / both) and optionally push to an Android device.
#
# Usage:
#   .\server-app\scripts\export_qwen3_tts_mnn.ps1 -QuantBits both -PushToDevice
#   .\server-app\scripts\export_qwen3_tts_mnn.ps1 -QuantBits both -UseDocker -PushToDevice
#   .\server-app\scripts\export_qwen3_tts_mnn.ps1 -QuantBits 4
#   .\server-app\scripts\export_qwen3_tts_mnn.ps1 -QuantBits 8 -QuantBlock 64
param(
    [ValidateSet("4", "8", "both")]
    [string]$QuantBits = "both",
    [int]$QuantBlock = 64,
    [string]$SourceDir = "",
    [string]$OutRoot = "",
    [switch]$UseDocker,
    [switch]$PushToDevice,
    [string]$DeviceSerial = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $SourceDir) { $SourceDir = Join-Path $RepoRoot "third_party\qwen3-tts-src" }
if (-not $OutRoot) { $OutRoot = Join-Path $RepoRoot "server-app\output\qwen3-tts-mnn" }

$LlmExportPy = Join-Path $RepoRoot "third_party\mnn-src\transformers\llm\export\llmexport.py"
$VenvPython = Join-Path $RepoRoot "third_party\.venv-mnn-export\Scripts\python.exe"

if (-not (Test-Path $LlmExportPy)) {
    throw "MNN llmexport.py not found at $LlmExportPy. Run server-app/scripts/build_mnn_android.ps1 first to clone MNN."
}
if (-not $UseDocker -and -not (Test-Path $VenvPython)) {
    throw "Export venv not found at $VenvPython. Use -UseDocker or create the venv with uv."
}
if (-not (Test-Path (Join-Path $SourceDir "config.json"))) {
    throw "Qwen3-TTS PyTorch model not found at $SourceDir (missing config.json)."
}

$Targets = if ($QuantBits -eq "both") { @(4, 8) } else { @([int]$QuantBits) }
New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

if ($UseDocker) {
    $MnnExportDir = Join-Path $RepoRoot "third_party\mnn-src\transformers\llm\export"
    $PipCacheDir = Join-Path $RepoRoot "third_party\.docker-pip-cache"
    New-Item -ItemType Directory -Force -Path $PipCacheDir | Out-Null
    $BitsCsv = ($Targets -join " ")
    $DockerCmd = @"
set -euo pipefail
pip install --cache-dir /pip-cache --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch torchaudio 'MNN==3.6.2' qwen-tts transformers onnx onnxslim onnxruntime sentencepiece Pillow requests tqdm yaspin numpy datasets peft accelerate protobuf
for BITS in $BitsCsv; do
  echo "=== Exporting Qwen3-TTS to MNN (\${BITS}bit, block=$QuantBlock) ==="
  mkdir -p /out/int\${BITS}
  python /mnn-export/llmexport.py --path /src --dst_path /out/int\${BITS} --export mnn --quant_bit \${BITS} --quant_block $QuantBlock
  rm -rf /out/int\${BITS}/onnx
done
"@
    & docker run --rm `
        -v "${MnnExportDir}:/mnn-export:ro" `
        -v "${SourceDir}:/src:ro" `
        -v "${OutRoot}:/out" `
        -v "${PipCacheDir}:/pip-cache" `
        python:3.11-slim bash -lc $DockerCmd
    if ($LASTEXITCODE -ne 0) {
        throw "Docker MNN export failed (exit=$LASTEXITCODE)"
    }
    foreach ($bits in $Targets) {
        $VariantDir = Join-Path $OutRoot "int$bits"
        $MnnFiles = Get-ChildItem -Path $VariantDir -Filter "*.mnn"
        if (-not $MnnFiles) { throw "No .mnn files generated in $VariantDir" }
        $TotalBytes = (Get-ChildItem -Path $VariantDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
        Write-Host ("[OK] int{0}: {1} .mnn files, total {2:N1} MB" -f $bits, $MnnFiles.Count, ($TotalBytes / 1MB))
    }
} else {
    foreach ($bits in $Targets) {
        $VariantDir = Join-Path $OutRoot "int$bits"
        New-Item -ItemType Directory -Force -Path $VariantDir | Out-Null

        Write-Host ""
        Write-Host "=== Exporting Qwen3-TTS to MNN (${bits}bit, block=$QuantBlock) -> $VariantDir ==="
        & $VenvPython $LlmExportPy `
            --path $SourceDir `
            --dst_path $VariantDir `
            --export mnn `
            --quant_bit $bits `
            --quant_block $QuantBlock
        if ($LASTEXITCODE -ne 0) {
            throw "llmexport.py failed for ${bits}bit (exit=$LASTEXITCODE)"
        }

        # Remove intermediate onnx/ directory to keep deployment compact
        $OnnxDir = Join-Path $VariantDir "onnx"
        if (Test-Path $OnnxDir) {
            Remove-Item -Recurse -Force $OnnxDir
        }

        $MnnFiles = Get-ChildItem -Path $VariantDir -Filter "*.mnn"
        if (-not $MnnFiles) {
            throw "No .mnn files generated in $VariantDir"
        }
        $TotalBytes = (Get-ChildItem -Path $VariantDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
        Write-Host ("[OK] int{0}: {1} .mnn files, total {2:N1} MB" -f $bits, $MnnFiles.Count, ($TotalBytes / 1MB))
    }
}

if ($PushToDevice) {
    $LocalProps = Join-Path $RepoRoot "local.properties"
    $SdkDir = $env:ANDROID_HOME
    if (-not $SdkDir -and (Test-Path $LocalProps)) {
        $line = Get-Content $LocalProps | Where-Object { $_ -match "^sdk\.dir=" } | Select-Object -First 1
        if ($line) { $SdkDir = ($line -replace "^sdk\.dir=", "") -replace "\\\\", "\" -replace "\\:", ":" }
    }
    $Adb = if ($SdkDir -and (Test-Path (Join-Path $SdkDir "platform-tools\adb.exe"))) {
        Join-Path $SdkDir "platform-tools\adb.exe"
    } else {
        "adb"
    }
    $AdbPrefix = if ($DeviceSerial) { @("-s", $DeviceSerial) } else { @() }
    $RemoteBase = "/storage/emulated/0/Android/data/com.wearai.localtts.server/files/models/qwen3-tts-mnn"

    Write-Host ""
    Write-Host "=== Pushing MNN model pack(s) to device: $RemoteBase ==="
    & $Adb @AdbPrefix shell "mkdir -p $RemoteBase"
    foreach ($bits in $Targets) {
        $VariantDir = Join-Path $OutRoot "int$bits"
        $RemoteVariant = "$RemoteBase/int$bits"
        & $Adb @AdbPrefix shell "rm -rf $RemoteVariant && mkdir -p $RemoteVariant"
        & $Adb @AdbPrefix push "$VariantDir/." "$RemoteVariant/"
        if ($LASTEXITCODE -ne 0) { throw "adb push failed for int$bits" }
    }
    Write-Host "[OK] Pushed int$($Targets -join ' & int') to $RemoteBase"
}
