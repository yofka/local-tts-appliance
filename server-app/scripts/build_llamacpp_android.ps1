#!/usr/bin/env pwsh
# Cross-compile ggml-org/llama.cpp (libllama + libmtmd + libggml + CPU + Adreno OpenCL)
# for Android arm64-v8a natively on Windows using Android SDK CMake/Ninja + Android NDK (r27+).
#
# Outputs:
#   server-app/src/main/jniLibs/arm64-v8a/
#     libggml-base.so, libggml.so, libggml-cpu.so, libggml-opencl.so, libllama.so, libmtmd.so
#   server-app/third_party/llamacpp-stage/include/
#     llama.h, ggml*.h, mtmd.h, mtmd-helper.h
#
# Note: libOpenCL.so from OpenCL-ICD-Loader is used ONLY at link time and is intentionally NOT
# copied into jniLibs so Android loads the device's /vendor/lib64/libOpenCL.so at runtime.
# With GGML_BACKEND_DL=ON, libggml-opencl.so is loaded dynamically via ggml_backend_load_all_from_path()
# so non-Qualcomm devices fall back cleanly to libggml-cpu.so without UnsatisfiedLinkError.

param(
    [string]$LlamaRef = "",
    [switch]$CpuOnly,
    [switch]$Clean
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ThirdPartyDir = Join-Path $RepoRoot "server-app\third_party"
$LlamaSrcDir = Join-Path $ThirdPartyDir "llama.cpp"
$LlamaBuildDir = Join-Path $LlamaSrcDir "build-android-arm64"
$OpenClStageDir = Join-Path $ThirdPartyDir "opencl-stage"
$OpenClHeadersDir = Join-Path $OpenClStageDir "OpenCL-Headers"
$OpenClIcdDir = Join-Path $OpenClStageDir "OpenCL-ICD-Loader"
$OpenClIcdBuildDir = Join-Path $OpenClIcdDir "build-android-arm64"
$StageIncludeDir = Join-Path $ThirdPartyDir "llamacpp-stage\include"
$JniLibsDir = Join-Path $RepoRoot "server-app\src\main\jniLibs\arm64-v8a"

# Locate Android SDK, NDK, CMake, Ninja
$LocalProps = Join-Path $RepoRoot "local.properties"
$SdkDir = $env:ANDROID_HOME
if (-not $SdkDir -and (Test-Path $LocalProps)) {
    $line = Get-Content $LocalProps | Where-Object { $_ -match "^sdk\.dir=" } | Select-Object -First 1
    if ($line) {
        $SdkDir = ($line -replace "^sdk\.dir=", "") -replace "\\\\", "\" -replace "\\:", ":"
    }
}
if (-not $SdkDir -or -not (Test-Path $SdkDir)) {
    throw "Android SDK not found. Set ANDROID_HOME or local.properties sdk.dir."
}

$NdkDir = Join-Path $SdkDir "ndk\27.2.12479018"
if (-not (Test-Path $NdkDir)) {
    $NdkDir = Get-ChildItem (Join-Path $SdkDir "ndk") -Directory | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
}
$CmakeBinDir = Get-ChildItem (Join-Path $SdkDir "cmake") -Directory | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
$CmakeExe = Join-Path $CmakeBinDir "bin\cmake.exe"
$NinjaExe = Join-Path $CmakeBinDir "bin\ninja.exe"
$ToolchainFile = Join-Path $NdkDir "build\cmake\android.toolchain.cmake"
$NdkLlvmBin = Join-Path $NdkDir "toolchains\llvm\prebuilt\windows-x86_64\bin"
$StripExe = Join-Path $NdkLlvmBin "llvm-strip.exe"
$ReadelfExe = Join-Path $NdkLlvmBin "llvm-readelf.exe"
$PythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $PythonExe) {
    $PythonExe = (Get-Command python3 -ErrorAction SilentlyContinue).Source
}
if (-not $PythonExe) {
    throw "Python 3 is required to embed OpenCL kernels for llama.cpp."
}

Write-Host "[llamacpp] SDK=$SdkDir"
Write-Host "[llamacpp] NDK=$NdkDir"
Write-Host "[llamacpp] CMake=$CmakeExe"
Write-Host "[llamacpp] Python=$PythonExe"

New-Item -ItemType Directory -Force -Path $ThirdPartyDir | Out-Null

# 1. Clone ggml-org/llama.cpp if absent
if (-not (Test-Path (Join-Path $LlamaSrcDir "CMakeLists.txt"))) {
    Write-Host "[llamacpp] Cloning ggml-org/llama.cpp..."
    if ($LlamaRef) {
        git clone --depth 1 --branch $LlamaRef https://github.com/ggml-org/llama.cpp.git $LlamaSrcDir
    } else {
        git clone --depth 1 https://github.com/ggml-org/llama.cpp.git $LlamaSrcDir
    }
    if ($LASTEXITCODE -ne 0) { throw "git clone llama.cpp failed" }
} elseif ($LlamaRef) {
    Write-Host "[llamacpp] Checking out $LlamaRef..."
    git -C $LlamaSrcDir fetch --depth 1 origin $LlamaRef
    if ($LASTEXITCODE -ne 0) { throw "git fetch failed" }
    git -C $LlamaSrcDir checkout FETCH_HEAD
    if ($LASTEXITCODE -ne 0) { throw "git checkout failed" }
}

if (-not (Test-Path (Join-Path $LlamaSrcDir "tools\mtmd\models\lfm3a-gen.cpp"))) {
    throw "llama.cpp at $LlamaSrcDir does not contain tools/mtmd/models/lfm3a-gen.cpp (requires b11960+ / v0.8.0+)."
}
$LlamaCommit = (git -C $LlamaSrcDir rev-parse --short HEAD).Trim()
Write-Host "[llamacpp] Source commit: $LlamaCommit"

# 2. Prepare OpenCL headers + link-time libOpenCL.so (unless -CpuOnly)
$OpenClArgs = @()
if (-not $CpuOnly) {
    New-Item -ItemType Directory -Force -Path $OpenClStageDir | Out-Null

    if (-not (Test-Path (Join-Path $OpenClHeadersDir "CL\cl.h"))) {
        Write-Host "[llamacpp] Cloning KhronosGroup/OpenCL-Headers..."
        git clone --depth 1 https://github.com/KhronosGroup/OpenCL-Headers.git $OpenClHeadersDir
        if ($LASTEXITCODE -ne 0) { throw "git clone OpenCL-Headers failed" }
    }
    if (-not (Test-Path (Join-Path $OpenClIcdDir "CMakeLists.txt"))) {
        Write-Host "[llamacpp] Cloning KhronosGroup/OpenCL-ICD-Loader..."
        git clone --depth 1 https://github.com/KhronosGroup/OpenCL-ICD-Loader.git $OpenClIcdDir
        if ($LASTEXITCODE -ne 0) { throw "git clone OpenCL-ICD-Loader failed" }
    }

    $OpenClHeadersCmake = ($OpenClHeadersDir -replace "\\", "/")
    $OpenClStubSo = Join-Path $OpenClIcdBuildDir "libOpenCL.so"
    if ($Clean -and (Test-Path $OpenClIcdBuildDir)) {
        Remove-Item -Recurse -Force $OpenClIcdBuildDir
    }
    if (-not (Test-Path $OpenClStubSo)) {
        Write-Host "[llamacpp] Building link-time libOpenCL.so (OpenCL-ICD-Loader, arm64-v8a)..."
        & $CmakeExe `
            -S $OpenClIcdDir `
            -B $OpenClIcdBuildDir `
            -G Ninja `
            "-DCMAKE_MAKE_PROGRAM=$NinjaExe" `
            "-DCMAKE_TOOLCHAIN_FILE=$ToolchainFile" `
            "-DANDROID_ABI=arm64-v8a" `
            "-DANDROID_PLATFORM=android-31" `
            "-DANDROID_STL=c++_shared" `
            "-DCMAKE_BUILD_TYPE=Release" `
            "-DCMAKE_PLATFORM_NO_VERSIONED_SONAME=ON" `
            "-DOPENCL_ICD_LOADER_HEADERS_DIR=$OpenClHeadersCmake" `
            "-DOPENCL_ICD_LOADER_BUILD_TESTING=OFF" `
            "-DBUILD_TESTING=OFF"
        if ($LASTEXITCODE -ne 0) { throw "OpenCL-ICD-Loader CMake configure failed" }

        & $CmakeExe --build $OpenClIcdBuildDir --target OpenCL -j
        if ($LASTEXITCODE -ne 0) { throw "OpenCL-ICD-Loader build failed" }
    }
    if (-not (Test-Path $OpenClStubSo)) {
        throw "Expected link-time libOpenCL.so not found at $OpenClStubSo"
    }

    $OpenClStubSoCmake = ($OpenClStubSo -replace "\\", "/")
    $OpenClArgs = @(
        "-DGGML_OPENCL=ON",
        "-DGGML_OPENCL_EMBED_KERNELS=ON",
        "-DGGML_OPENCL_USE_ADRENO_KERNELS=ON",
        "-DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF",
        "-DOpenCL_INCLUDE_DIR=$OpenClHeadersCmake",
        "-DOpenCL_LIBRARY=$OpenClStubSoCmake"
    )
    Write-Host "[llamacpp] OpenCL backend ENABLED (link-time libOpenCL.so -> $OpenClStubSo)"
} else {
    $OpenClArgs = @("-DGGML_OPENCL=OFF")
    Write-Host "[llamacpp] OpenCL backend DISABLED (-CpuOnly)"
}

# 3. Configure & build llama.cpp (libllama + libmtmd + dynamic ggml backends)
if ($Clean -and (Test-Path $LlamaBuildDir)) {
    Remove-Item -Recurse -Force $LlamaBuildDir
}

$PythonCmake = ($PythonExe -replace "\\", "/")
$CmakeArgs = @(
    "-S", $LlamaSrcDir,
    "-B", $LlamaBuildDir,
    "-G", "Ninja",
    "-DCMAKE_MAKE_PROGRAM=$NinjaExe",
    "-DCMAKE_TOOLCHAIN_FILE=$ToolchainFile",
    "-DANDROID_ABI=arm64-v8a",
    "-DANDROID_PLATFORM=android-31",
    "-DANDROID_STL=c++_shared",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_PLATFORM_NO_VERSIONED_SONAME=ON",
    "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-z,max-page-size=16384",
    "-DCMAKE_MODULE_LINKER_FLAGS=-Wl,-z,max-page-size=16384",
    "-DPython3_EXECUTABLE=$PythonCmake",
    "-DBUILD_SHARED_LIBS=ON",
    "-DGGML_BACKEND_DL=ON",
    "-DGGML_NATIVE=OFF",
    "-DGGML_CPU_ALL_VARIANTS=OFF",
    "-DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod+i8mm",
    "-DGGML_OPENMP=OFF",
    "-DGGML_LLAMAFILE=OFF",
    "-DLLAMA_BUILD_MTMD=ON",
    "-DLLAMA_BUILD_COMMON=OFF",
    "-DLLAMA_BUILD_TOOLS=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_SERVER=OFF",
    "-DLLAMA_BUILD_APP=OFF",
    "-DLLAMA_BUILD_UI=OFF",
    "-DLLAMA_BUILD_HTML=OFF",
    "-DLLAMA_CURL=OFF"
) + $OpenClArgs

Write-Host "[llamacpp] Configuring CMake for Android arm64-v8a (CPU armv8.2-a+fp16+dotprod+i8mm, 16KB pages, GGML_BACKEND_DL=ON)..."
& $CmakeExe @CmakeArgs
if ($LASTEXITCODE -ne 0) { throw "llama.cpp CMake configure failed" }

$BuildTargets = @("ggml-base", "ggml", "ggml-cpu", "llama", "mtmd")
if (-not $CpuOnly) {
    $BuildTargets += "ggml-opencl"
}
Write-Host "[llamacpp] Building targets: $($BuildTargets -join ', ')..."
& $CmakeExe --build $LlamaBuildDir --target @BuildTargets -j
if ($LASTEXITCODE -ne 0) { throw "llama.cpp CMake build failed" }

# 4. Locate built .so files, verify SONAME / NEEDED / 16KB page alignment, and stage into jniLibs
$ExpectedLibs = @("libggml-base.so", "libggml.so", "libggml-cpu.so", "libllama.so", "libmtmd.so")
if (-not $CpuOnly) {
    $ExpectedLibs += "libggml-opencl.so"
}

New-Item -ItemType Directory -Force -Path $JniLibsDir, $StageIncludeDir | Out-Null

# Remove stale libggml-opencl.so if building -CpuOnly
if ($CpuOnly) {
    $staleOcl = Join-Path $JniLibsDir "libggml-opencl.so"
    if (Test-Path $staleOcl) { Remove-Item -Force $staleOcl }
}

foreach ($libName in $ExpectedLibs) {
    $found = Get-ChildItem -Path $LlamaBuildDir -Recurse -File -Filter $libName | Select-Object -First 1
    if (-not $found) {
        throw "Expected built shared library not found: $libName under $LlamaBuildDir"
    }
    $dst = Join-Path $JniLibsDir $libName
    & $StripExe --strip-unneeded -o $dst $found.FullName
    if ($LASTEXITCODE -ne 0) { throw "llvm-strip failed for $libName" }

    Write-Host "[llamacpp] Verifying $libName ($([math]::Round((Get-Item $dst).Length / 1MB, 2)) MB):"
    $dynLines = & $ReadelfExe -d $dst
    $soname = $dynLines | Select-String "SONAME"
    $needed = $dynLines | Select-String "NEEDED"
    $loads = & $ReadelfExe -l $dst | Select-String "LOAD"
    if ($soname) { Write-Host "  $($soname -join "`n  ")" }
    if ($needed) { Write-Host "  $($needed -join "`n  ")" }
    if ($loads)  { Write-Host "  $($loads -join "`n  ")" }
}

# 5. Stage public headers for llamacpp_tts_jni.cpp
$HeadersToStage = @(
    (Join-Path $LlamaSrcDir "include\llama.h"),
    (Join-Path $LlamaSrcDir "tools\mtmd\mtmd.h"),
    (Join-Path $LlamaSrcDir "tools\mtmd\mtmd-helper.h")
)
foreach ($hdr in $HeadersToStage) {
    if (-not (Test-Path $hdr)) { throw "Expected header missing: $hdr" }
    Copy-Item -Force $hdr $StageIncludeDir
}
Get-ChildItem -Path (Join-Path $LlamaSrcDir "ggml\include") -Filter "*.h" -File | ForEach-Object {
    Copy-Item -Force $_.FullName $StageIncludeDir
}

# Record staged commit for diagnostics
Set-Content -Path (Join-Path $ThirdPartyDir "llamacpp-stage\VERSION.txt") -Value "commit=$LlamaCommit`nopencl=$(-not $CpuOnly)" -Encoding UTF8

Write-Host "[OK] Staged llama.cpp ($LlamaCommit) libraries -> $JniLibsDir"
Write-Host "[OK] Staged llama.cpp headers -> $StageIncludeDir"
