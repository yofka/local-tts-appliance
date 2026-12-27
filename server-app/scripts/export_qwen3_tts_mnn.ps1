#!/usr/bin/env pwsh
# Convert a Hugging Face Qwen3-TTS-12Hz PyTorch checkpoint to Alibaba MNN 3.6.2 format
# (supporting 4bit / 8bit / both) and optionally push to an Android device.
#
# Usage:
#   .\server-app\scripts\export_qwen3_tts_mnn.ps1 -QuantBits both -UseWslc -PushToDevice
#   .\server-app\scripts\export_qwen3_tts_mnn.ps1 -QuantBits both -UseDocker -PushToDevice
#   .\server-app\scripts\export_qwen3_tts_mnn.ps1 -QuantBits 4
#   .\server-app\scripts\export_qwen3_tts_mnn.ps1 -QuantBits 8 -QuantBlock 64
param(
    [ValidateSet("4", "8", "both")]
    [string]$QuantBits = "both",
    [int]$QuantBlock = 64,
    [string]$SourceDir = "",
    [string]$OutRoot = "",
    [string]$RemoteSubDir = "qwen3-tts-mnn",
    [switch]$UseWslc,
    [switch]$UseDocker,
    [switch]$PushToDevice,
    [string]$DeviceSerial = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $SourceDir) {
    $SourceDir = Join-Path $RepoRoot "third_party\qwen3-tts-src"
} elseif (-not [System.IO.Path]::IsPathRooted($SourceDir)) {
    $SourceDir = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $SourceDir))
}
if (-not $OutRoot) {
    $OutRoot = Join-Path $RepoRoot "server-app\output\qwen3-tts-mnn"
} elseif (-not [System.IO.Path]::IsPathRooted($OutRoot)) {
    $OutRoot = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $OutRoot))
}

$LlmExportPy = Join-Path $RepoRoot "third_party\mnn-src\transformers\llm\export\llmexport.py"
$VenvPython = Join-Path $RepoRoot "third_party\.venv-mnn-export\Scripts\python.exe"

if (-not (Test-Path $LlmExportPy)) {
    throw "MNN llmexport.py not found at $LlmExportPy. Run server-app/scripts/build_mnn_android.ps1 first to clone MNN."
}
$UseContainer = $UseWslc -or $UseDocker
if (-not $UseContainer -and -not (Test-Path $VenvPython)) {
    throw "Export venv not found at $VenvPython. Use -UseWslc, -UseDocker, or create the venv with uv."
}
if (-not (Test-Path (Join-Path $SourceDir "config.json"))) {
    throw "Qwen3-TTS PyTorch model not found at $SourceDir (missing config.json)."
}

$Targets = if ($QuantBits -eq "both") { @(4, 8) } else { @([int]$QuantBits) }
New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

if ($UseContainer) {
    $RuntimeExe = if ($UseWslc) { "wslc" } else { "docker" }
    $MnnSrcDir = Join-Path $RepoRoot "third_party\mnn-src"
    $PipCacheDir = Join-Path $RepoRoot "third_party\.container-uv-cache"
    $MnnConvertCacheDir = Join-Path $RepoRoot "third_party\.container-mnnconvert"
    New-Item -ItemType Directory -Force -Path $PipCacheDir, $MnnConvertCacheDir | Out-Null
    $BitsCsv = ($Targets -join " ")
    $ContainerScript = @'
#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
export UV_LINK_MODE=copy
apt-get update -qq
apt-get install -y -qq --no-install-recommends libgomp1 libsndfile1 sox >/dev/null

MNNCONVERT_BIN="/mnnconvert-cache/MNNConvert"
if [[ ! -x "$MNNCONVERT_BIN" ]]; then
  echo "=== Building MNNConvert from matching mnn-src (cached for future runs) ==="
  apt-get install -y -qq --no-install-recommends build-essential cmake ninja-build >/dev/null
  mkdir -p /tmp/mnnconvert-build
  cmake -S /mnn-src -B /tmp/mnnconvert-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DMNN_BUILD_SHARED_LIBS=OFF \
    -DMNN_BUILD_CONVERTER=ON \
    -DMNN_BUILD_TOOLS=OFF \
    -DMNN_BUILD_DEMO=OFF \
    -DMNN_BUILD_TRAIN=OFF \
    -DMNN_BUILD_LLM=OFF \
    -DMNN_SUPPORT_TRANSFORMER_FUSE=ON
  cmake --build /tmp/mnnconvert-build --target MNNConvert -j"$(nproc)"
  cp -f /tmp/mnnconvert-build/MNNConvert "$MNNCONVERT_BIN"
  chmod +x "$MNNCONVERT_BIN"
  rm -rf /tmp/mnnconvert-build
fi

pip install -q --no-cache-dir uv
uv pip install --system --cache-dir /uv-cache \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  torch torchaudio qwen-tts transformers onnx onnxslim onnxruntime sentencepiece Pillow requests tqdm yaspin numpy datasets peft accelerate protobuf

for BITS in $QUANT_BITS_LIST; do
  echo "=== Exporting Qwen3-TTS to MNN (${BITS}bit, block=${QUANT_BLOCK}) ==="
  WORK_OUT="/tmp/qwen3_mnn_int${BITS}"
  rm -rf "$WORK_OUT"
  mkdir -p "$WORK_OUT"
  pushd "$WORK_OUT" >/dev/null
  python /mnn-src/transformers/llm/export/llmexport.py \
    --path /src \
    --dst_path "$WORK_OUT" \
    --mnnconvert "$MNNCONVERT_BIN" \
    --export mnn \
    --quant_bit "${BITS}" \
    --quant_block "${QUANT_BLOCK}"
  popd >/dev/null
  rm -rf "$WORK_OUT/onnx" "$WORK_OUT/.export.log" "$WORK_OUT/.__convert_external_data.bin"
  rm -rf "/out/int${BITS}"
  mkdir -p "/out/int${BITS}"
  cp -a "$WORK_OUT/." "/out/int${BITS}/"
  rm -rf "$WORK_OUT"
done
'@ -replace "`r`n", "`n"

    $RunnerScriptPath = Join-Path $OutRoot "_run_export.sh"
    [System.IO.File]::WriteAllText($RunnerScriptPath, $ContainerScript, (New-Object System.Text.UTF8Encoding($false)))

    Write-Host "=== Running MNN export inside Linux container ($RuntimeExe) ==="
    try {
        & $RuntimeExe run --rm `
            -e "QUANT_BITS_LIST=$BitsCsv" `
            -e "QUANT_BLOCK=$QuantBlock" `
            -v "${MnnSrcDir}:/mnn-src:ro" `
            -v "${SourceDir}:/src:ro" `
            -v "${OutRoot}:/out" `
            -v "${PipCacheDir}:/uv-cache" `
            -v "${MnnConvertCacheDir}:/mnnconvert-cache" `
            python:3.11-slim-bookworm bash /out/_run_export.sh
        if ($LASTEXITCODE -ne 0) {
            throw "$RuntimeExe MNN export failed (exit=$LASTEXITCODE)"
        }
    } finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $RunnerScriptPath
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
    $RemoteBase = "/storage/emulated/0/Android/data/com.wearai.localtts.server/files/models/$RemoteSubDir"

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
