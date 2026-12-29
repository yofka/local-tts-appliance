#!/usr/bin/env pwsh
# Cross-compile neuphonic/neutts (NeuTTS Mini 1) shared library `libneutts.so` for Android arm64-v8a
# natively on Windows using Android SDK CMake/Ninja + Android NDK (r27+) + Python 3 (no WSL/MSVC needed).
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$NeuTtsRoot = Join-Path $RepoRoot "server-app\third_party\neutts"
$RuntimeDir = Join-Path $NeuTtsRoot "runtime"
# Short build path avoids Windows 260-char MAX_PATH failures in KleidiAI ukernel filenames.
$BuildDir = Join-Path ([System.IO.Path]::GetTempPath()) "neutts-arm64"
$StageIncludeDir = Join-Path $RepoRoot "server-app\third_party\neutts-stage\include"
$JniLibsDir = Join-Path $RepoRoot "server-app\src\main\jniLibs\arm64-v8a"
$AssetsNeuTtsDir = Join-Path $RepoRoot "server-app\src\main\assets\neutts"

if (-not (Test-Path (Join-Path $RuntimeDir "CMakeLists.txt"))) {
    Write-Host "[neutts] Cloning neuphonic/neutts v2.1.0..."
    New-Item -ItemType Directory -Force -Path (Split-Path $NeuTtsRoot) | Out-Null
    git clone --depth 1 --branch v2.1.0 https://github.com/neuphonic/neutts.git $NeuTtsRoot
    if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
}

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
$NmExe = Join-Path $NdkLlvmBin "llvm-nm.exe"

Write-Host "[neutts] SDK=$SdkDir"
Write-Host "[neutts] NDK=$NdkDir"
Write-Host "[neutts] CMake=$CmakeExe"

# 1. Fetch ICU 78.3 sources once and build trimmed icudt78l.dat (~0.8 MB) with Python (cross-compile friendly)
$IcuCacheDir = Join-Path $RuntimeDir "build-icu-cache"
$IcuTgz = Join-Path $IcuCacheDir "icu4c-78.3-sources.tgz"
$IcuSrcDir = Join-Path $IcuCacheDir "icu"
$IcuTrimmedDat = Join-Path $IcuCacheDir "icudt78l-trimmed.dat"
$IcuDataLst = Join-Path $RuntimeDir "cmake\icu\data.lst"
$TrimScript = Join-Path $PSScriptRoot "trim_icu_dat.py"

New-Item -ItemType Directory -Force -Path $IcuCacheDir | Out-Null
if (-not (Test-Path $IcuTgz)) {
    Write-Host "[neutts] Downloading ICU 78.3 sources..."
    curl.exe -fL -o $IcuTgz "https://github.com/unicode-org/icu/releases/download/release-78.3/icu4c-78.3-sources.tgz"
    if ($LASTEXITCODE -ne 0) { throw "Failed to download ICU 78.3 sources" }
}
$expectedSha = "3a2e7a47604ba702f345878308e6fefeca612ee895cf4a5f222e7955fabfe0c0"
$actualSha = (Get-FileHash -Algorithm SHA256 $IcuTgz).Hash.ToLowerInvariant()
if ($actualSha -ne $expectedSha) {
    throw "ICU 78.3 SHA256 mismatch: expected $expectedSha, got $actualSha"
}
if (-not (Test-Path (Join-Path $IcuSrcDir "source\data\in\icudt78l.dat"))) {
    Write-Host "[neutts] Extracting ICU 78.3 sources..."
    tar -xzf $IcuTgz -C $IcuCacheDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to extract ICU 78.3 sources" }
}
if (-not (Test-Path $IcuTrimmedDat)) {
    Write-Host "[neutts] Trimming icudt78l.dat using data.lst..."
    python $TrimScript --in-dat (Join-Path $IcuSrcDir "source\data\in\icudt78l.dat") --list $IcuDataLst --out-dat $IcuTrimmedDat
    if ($LASTEXITCODE -ne 0) { throw "trim_icu_dat.py failed" }
}

# 2. Patch runtime/cmake/icu/CMakeLists.txt idempotently so cross-compile can supply NEUTTS_ICU_PREBUILT_DAT
#    and avoid building/executing host `neutts_icupkg`, plus ensure forward slashes in .incbin path.
$IcuCmakePath = Join-Path $RuntimeDir "cmake\icu\CMakeLists.txt"
$IcuCmakeContent = Get-Content -Raw -Encoding UTF8 $IcuCmakePath
if ($IcuCmakeContent -notmatch "NEUTTS_ICU_PREBUILT_DAT") {
    Write-Host "[neutts] Patching runtime/cmake/icu/CMakeLists.txt for cross-compiled prebuilt ICU .dat..."
    $targetBlock = @"
set(NEUTTS_ICU_DATA `${CMAKE_CURRENT_BINARY_DIR}/icudt78l.dat)
set(items `${CMAKE_CURRENT_BINARY_DIR}/items)
file(MAKE_DIRECTORY `${items})
add_custom_command(OUTPUT `${NEUTTS_ICU_DATA}
    COMMAND neutts_icupkg -x `${CMAKE_CURRENT_SOURCE_DIR}/data.lst -d `${items} `${src}/data/in/icudt78l.dat
    COMMAND neutts_icupkg -tl -a `${CMAKE_CURRENT_SOURCE_DIR}/data.lst -s `${items} new `${NEUTTS_ICU_DATA}
    DEPENDS neutts_icupkg data.lst VERBATIM)
add_custom_target(neutts_icu_dat DEPENDS `${NEUTTS_ICU_DATA})
configure_file(data.c.in `${CMAKE_CURRENT_BINARY_DIR}/data.c @ONLY)
add_library(neutts_icu_data STATIC EXCLUDE_FROM_ALL `${CMAKE_CURRENT_BINARY_DIR}/data.c)
set_source_files_properties(`${CMAKE_CURRENT_BINARY_DIR}/data.c PROPERTIES OBJECT_DEPENDS `${NEUTTS_ICU_DATA})
set_target_properties(neutts_icu_data PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_dependencies(neutts_icu_data neutts_icu_dat)
"@
    $replacementBlock = @"
if(NEUTTS_ICU_PREBUILT_DAT)
    file(TO_CMAKE_PATH "`${NEUTTS_ICU_PREBUILT_DAT}" NEUTTS_ICU_DATA)
    configure_file(data.c.in `${CMAKE_CURRENT_BINARY_DIR}/data.c @ONLY)
    add_library(neutts_icu_data STATIC EXCLUDE_FROM_ALL `${CMAKE_CURRENT_BINARY_DIR}/data.c)
    set_source_files_properties(`${CMAKE_CURRENT_BINARY_DIR}/data.c PROPERTIES OBJECT_DEPENDS "`${NEUTTS_ICU_DATA}")
    set_target_properties(neutts_icu_data PROPERTIES POSITION_INDEPENDENT_CODE ON)
else()
    set(NEUTTS_ICU_DATA `${CMAKE_CURRENT_BINARY_DIR}/icudt78l.dat)
    set(items `${CMAKE_CURRENT_BINARY_DIR}/items)
    file(MAKE_DIRECTORY `${items})
    add_custom_command(OUTPUT `${NEUTTS_ICU_DATA}
        COMMAND neutts_icupkg -x `${CMAKE_CURRENT_SOURCE_DIR}/data.lst -d `${items} `${src}/data/in/icudt78l.dat
        COMMAND neutts_icupkg -tl -a `${CMAKE_CURRENT_SOURCE_DIR}/data.lst -s `${items} new `${NEUTTS_ICU_DATA}
        DEPENDS neutts_icupkg data.lst VERBATIM)
    add_custom_target(neutts_icu_dat DEPENDS `${NEUTTS_ICU_DATA})
    configure_file(data.c.in `${CMAKE_CURRENT_BINARY_DIR}/data.c @ONLY)
    add_library(neutts_icu_data STATIC EXCLUDE_FROM_ALL `${CMAKE_CURRENT_BINARY_DIR}/data.c)
    set_source_files_properties(`${CMAKE_CURRENT_BINARY_DIR}/data.c PROPERTIES OBJECT_DEPENDS `${NEUTTS_ICU_DATA})
    set_target_properties(neutts_icu_data PROPERTIES POSITION_INDEPENDENT_CODE ON)
    add_dependencies(neutts_icu_data neutts_icu_dat)
endif()
"@
    $normContent = $IcuCmakeContent -replace "`r`n", "`n"
    $normTarget = $targetBlock -replace "`r`n", "`n"
    $normRepl = $replacementBlock -replace "`r`n", "`n"
    if (-not $normContent.Contains($normTarget)) {
        throw "Could not find expected block in $IcuCmakePath"
    }
    $patched = $normContent.Replace($normTarget, $normRepl)
    [System.IO.File]::WriteAllText($IcuCmakePath, $patched, (New-Object System.Text.UTF8Encoding($false)))
}

# 3. Configure & build libneutts.so for arm64-v8a (API 31, fp16+dotprod + runtime i8mm, 16KB pages, telemetry OFF)
$IcuSrcCmake = ($IcuSrcDir -replace "\\", "/")
$IcuDatCmake = ($IcuTrimmedDat -replace "\\", "/")

Write-Host "[neutts] Configuring CMake for Android arm64-v8a (fp16+dotprod + KleidiAI, telemetry OFF, 16KB page align)..."
& $CmakeExe `
    -S $RuntimeDir `
    -B $BuildDir `
    -G Ninja `
    "-DCMAKE_MAKE_PROGRAM=$NinjaExe" `
    "-DCMAKE_TOOLCHAIN_FILE=$ToolchainFile" `
    "-DANDROID_ABI=arm64-v8a" `
    "-DANDROID_PLATFORM=android-31" `
    "-DANDROID_STL=c++_static" `
    "-DCMAKE_BUILD_TYPE=Release" `
    "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-z,max-page-size=16384" `
    "-DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod" `
    "-DGGML_CPU_KLEIDIAI=ON" `
    "-DNEUTTS_SHARED=ON" `
    "-DNEUTTS_CLI=OFF" `
    "-DNEUTTS_TESTS=OFF" `
    "-DNEUTTS_JAPANESE=ON" `
    "-DNEUTTS_CHINESE=ON" `
    "-DNEUTTS_TELEMETRY_DEFAULT=-1" `
    "-DNEUTTS_TELEMETRY_URL=" `
    "-DFETCHCONTENT_SOURCE_DIR_NEUTTS_ICU=$IcuSrcCmake" `
    "-DNEUTTS_ICU_PREBUILT_DAT=$IcuDatCmake"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

Write-Host "[neutts] Building target 'neutts'..."
& $CmakeExe --build $BuildDir --target neutts -j
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

$BuiltSo = Join-Path $BuildDir "libneutts.so"
if (-not (Test-Path $BuiltSo)) { throw "Expected shared library missing: $BuiltSo" }

# 4. Verify 16KB page alignment & dynamic dependencies
Write-Host "[neutts] Verifying ELF NEEDED and 16KB LOAD alignment..."
& $ReadelfExe -d $BuiltSo | Select-String "NEEDED"
& $ReadelfExe -l $BuiltSo | Select-String "LOAD"

# 5. Stage stripped libneutts.so, neutts.h, neutts-data/, and bundled preset voices into server-app
New-Item -ItemType Directory -Force -Path $JniLibsDir, $StageIncludeDir, $AssetsNeuTtsDir | Out-Null
$StagedSo = Join-Path $JniLibsDir "libneutts.so"
& $StripExe --strip-unneeded -o $StagedSo $BuiltSo
if ($LASTEXITCODE -ne 0) { throw "llvm-strip failed" }

Copy-Item -Force (Join-Path $RuntimeDir "include\neutts.h") (Join-Path $StageIncludeDir "neutts.h")

$StagedDataDir = Join-Path $AssetsNeuTtsDir "neutts-data"
if (Test-Path $StagedDataDir) { Remove-Item -Recurse -Force $StagedDataDir }
Copy-Item -Recurse -Force (Join-Path $BuildDir "neutts-data") $StagedDataDir

$StagedVoicesDir = Join-Path $AssetsNeuTtsDir "voices"
New-Item -ItemType Directory -Force -Path $StagedVoicesDir | Out-Null
$SrcVoicesDir = Join-Path $NeuTtsRoot "neutts\voices"
foreach ($v in @(
    "haruka.mtv", "ren.mtv", "kenji.mtv",
    "nora.mtv", "arthur.mtv", "amelia.mtv", "oscar.mtv",
    "valeria.mtv", "javier.mtv", "lucia.mtv", "carmen.mtv", "diego.mtv",
    "voices.json"
)) {
    $srcPath = Join-Path $SrcVoicesDir $v
    if (Test-Path $srcPath) {
        Copy-Item -Force $srcPath (Join-Path $StagedVoicesDir $v)
    }
}

Write-Host "[OK] Staged libneutts.so -> $StagedSo ($([math]::Round((Get-Item $StagedSo).Length / 1MB, 2)) MB)"
Write-Host "[OK] Staged neutts.h -> $(Join-Path $StageIncludeDir 'neutts.h')"
Write-Host "[OK] Staged neutts-data & preset voices -> $AssetsNeuTtsDir"
