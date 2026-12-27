#!/usr/bin/env pwsh
# Cross-compile Alibaba MNN (LLM + Audio, including Qwen3-TTS support)
# for Android arm64-v8a and install shared libraries + headers into
# server-app/src/main/{jniLibs,cpp/third_party/mnn}.
param(
    [string]$MnnRepoUrl = "https://github.com/alibaba/MNN.git",
    [string]$MnnRef = "master",
    [string]$AndroidAbi = "arm64-v8a",
    [string]$AndroidPlatform = "android-31",
    [switch]$EnableQnn,
    [int]$Jobs = [Math]::Max(1, [Environment]::ProcessorCount)
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$WorkDir = Join-Path $RepoRoot "third_party\mnn-src"
$BuildDir = Join-Path $RepoRoot "third_party\mnn-build-$AndroidAbi"
$JniLibsDir = Join-Path $RepoRoot "server-app\src\main\jniLibs\$AndroidAbi"
$HdrDir = Join-Path $RepoRoot "server-app\src\main\cpp\third_party\mnn\include"

# Locate Android SDK, NDK, CMake, Ninja
$LocalProps = Join-Path $RepoRoot "local.properties"
$SdkDir = $env:ANDROID_HOME
if (-not $SdkDir) { $SdkDir = $env:ANDROID_SDK_ROOT }
if (-not $SdkDir -and (Test-Path $LocalProps)) {
    $line = Get-Content $LocalProps | Where-Object { $_ -match "^sdk\.dir=" } | Select-Object -First 1
    if ($line) {
        $SdkDir = ($line -replace "^sdk\.dir=", "") -replace "\\\\", "\" -replace "\\:", ":"
    }
}
if (-not $SdkDir -or -not (Test-Path $SdkDir)) {
    throw "Android SDK not found. Set ANDROID_HOME or local.properties sdk.dir."
}

$NdkDir = $env:ANDROID_NDK_HOME
if (-not $NdkDir -or -not (Test-Path $NdkDir)) {
    $PreferredNdk = Join-Path $SdkDir "ndk\27.2.12479018"
    if (Test-Path $PreferredNdk) {
        $NdkDir = $PreferredNdk
    } else {
        $NdkDir = Get-ChildItem (Join-Path $SdkDir "ndk") -Directory |
            Sort-Object Name -Descending |
            Select-Object -First 1 -ExpandProperty FullName
    }
}
$ToolchainFile = Join-Path $NdkDir "build\cmake\android.toolchain.cmake"
if (-not (Test-Path $ToolchainFile)) {
    throw "Android NDK toolchain not found at $ToolchainFile"
}

$CmakeBinDir = Get-ChildItem (Join-Path $SdkDir "cmake") -Directory |
    Sort-Object Name -Descending |
    Select-Object -First 1 -ExpandProperty FullName
$CmakeExe = Join-Path $CmakeBinDir "bin\cmake.exe"
$NinjaExe = Join-Path $CmakeBinDir "bin\ninja.exe"
if (-not (Test-Path $CmakeExe) -or -not (Test-Path $NinjaExe)) {
    throw "Android SDK CMake/Ninja not found under $CmakeBinDir"
}

Write-Host "[mnn] SDK=$SdkDir"
Write-Host "[mnn] NDK=$NdkDir"
Write-Host "[mnn] CMake=$CmakeExe"
Write-Host "[mnn] Ninja=$NinjaExe (jobs=$Jobs)"

New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "third_party"), $JniLibsDir, (Join-Path $HdrDir "llm") | Out-Null

if (-not (Test-Path (Join-Path $WorkDir ".git"))) {
    Write-Host "=== Cloning Alibaba MNN ($MnnRef) ==="
    git clone --depth 1 --branch $MnnRef $MnnRepoUrl $WorkDir
    if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
} else {
    Write-Host "=== Using existing MNN checkout at $WorkDir ==="
}

$Pr5064Patch = Join-Path $PSScriptRoot "patches\mnn_qwen3_tts_pr5064.patch"
if (Test-Path $Pr5064Patch) {
    $omniCpp = Join-Path $WorkDir "transformers\llm\engine\src\omni.cpp"
    if ((Test-Path $omniCpp) -and -not (Select-String -Path $omniCpp -Pattern "codec_default_speaker_id" -Quiet)) {
        Write-Host "=== Applying Qwen3-TTS PR #5064 + 1.7B CustomVoice patch ($Pr5064Patch) ==="
        git -C $WorkDir apply --whitespace=nowarn $Pr5064Patch
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "PR #5064 / 1.7B CustomVoice patch did not apply cleanly; continuing."
        }
    } else {
        Write-Host "[mnn] Qwen3-TTS PR #5064 + 1.7B CustomVoice fix already present in $WorkDir"
    }
}
$Export1b7Patch = Join-Path $PSScriptRoot "patches\mnn_qwen3_tts_1b7_export.patch"
if (Test-Path $Export1b7Patch) {
    $talkerPy = Join-Path $WorkDir "transformers\llm\export\utils\talker.py"
    if ((Test-Path $talkerPy) -and -not (Select-String -Path $talkerPy -Pattern "non_streaming_mode" -Quiet)) {
        Write-Host "=== Applying Qwen3-TTS 1.7B CustomVoice export patch ($Export1b7Patch) ==="
        git -C $WorkDir apply --whitespace=nowarn $Export1b7Patch
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "1.7B CustomVoice export patch did not apply cleanly; continuing."
        }
    }
}

$CmakeArgs = @(
    "-S", $WorkDir,
    "-B", $BuildDir,
    "-G", "Ninja",
    "-DCMAKE_MAKE_PROGRAM=$NinjaExe",
    "-DCMAKE_TOOLCHAIN_FILE=$ToolchainFile",
    "-DANDROID_ABI=$AndroidAbi",
    "-DANDROID_PLATFORM=$AndroidPlatform",
    "-DANDROID_STL=c++_shared",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-z,max-page-size=16384",
    "-DMNN_BUILD_FOR_ANDROID_COMMAND=ON",
    "-DMNN_USE_LOGCAT=ON",
    "-DMNN_BUILD_SHARED_LIBS=ON",
    "-DMNN_SEP_BUILD=ON",
    "-DMNN_BUILD_LLM=ON",
    "-DMNN_BUILD_LLM_OMNI=ON",
    "-DMNN_LLM_BUILD_DEMO=OFF",
    "-DMNN_BUILD_AUDIO=ON",
    "-DMNN_LOW_MEMORY=ON",
    "-DMNN_SUPPORT_TRANSFORMER_FUSE=ON",
    "-DMNN_ARM82=ON",
    "-DMNN_OPENCL=ON"
)

if ($EnableQnn) {
    $CmakeArgs += @("-DMNN_QNN=ON", "-DMNN_WITH_PLUGIN=ON")
}

Write-Host "=== Configuring MNN for Android $AndroidAbi ($AndroidPlatform) ==="
& $CmakeExe @CmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

Write-Host "=== Building MNN LLM + Omni + Audio ==="
& $CmakeExe --build $BuildDir --target llm MNN MNN_Express MNN_CL MNNAudio MNNOpenCV -j $Jobs
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

Write-Host "=== Copying shared libraries and headers into server-app ==="
$Libs = Get-ChildItem -Path $BuildDir -Recurse -File -Filter "*.so" | Where-Object {
    $_.Name -like "libMNN*.so" -or $_.Name -eq "libllm.so" -or $_.Name -like "libmnn_*.so"
}
if (-not $Libs) {
    throw "No MNN .so libraries found under $BuildDir"
}
foreach ($lib in $Libs) {
    $dest = Join-Path $JniLibsDir $lib.Name
    Copy-Item -Force $lib.FullName $dest
    Write-Host "  copied $($lib.Name) ($($lib.Length) bytes)"
}

$MnnHeaderDest = Join-Path $HdrDir "MNN"
if (Test-Path $MnnHeaderDest) { Remove-Item -Recurse -Force $MnnHeaderDest }
Copy-Item -Recurse -Force (Join-Path $WorkDir "include\MNN") $MnnHeaderDest

$LlmIncludeSrc = Join-Path $WorkDir "transformers\llm\engine\include\llm"
if (Test-Path $LlmIncludeSrc) {
    Copy-Item -Recurse -Force (Join-Path $LlmIncludeSrc "*") (Join-Path $HdrDir "llm")
}

$OmniHpp = Join-Path $WorkDir "transformers\llm\engine\src\omni.hpp"
if (Test-Path $OmniHpp) {
    Copy-Item -Force $OmniHpp $HdrDir
}

Write-Host ""
Write-Host "[OK] MNN Android libraries installed to $JniLibsDir"
Write-Host "Build APK with MNN linked:"
Write-Host "  .\gradlew.bat :server-app:assembleDebug -PlocalTtsEnableNative=true -PlocalTtsEnableMnn=true"
