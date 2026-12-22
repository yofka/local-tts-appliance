#!/usr/bin/env pwsh
# Cross-compile nyosegawa/irodori-cpu static library (libirodori.a) for Android arm64-v8a
# using Android NDK r27 and Android SDK CMake/Ninja.
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$SrcDir = Join-Path $RepoRoot "server-app\third_party\irodori-cpu"
$BuildDir = Join-Path $SrcDir "build-android-arm64"
$StageDir = Join-Path $SrcDir "android-arm64"

if (-not (Test-Path (Join-Path $SrcDir "CMakeLists.txt"))) {
    Write-Host "[irodori-cpu] Cloning nyosegawa/irodori-cpu..."
    git clone --depth 1 https://github.com/nyosegawa/irodori-cpu.git $SrcDir
    if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
}

$PerfPatch = Join-Path $PSScriptRoot "patches\irodori_cpu_android_perf.patch"
if (Test-Path $PerfPatch) {
    git -C $SrcDir apply --check $PerfPatch 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[irodori-cpu] Applying Android perf patch (resident cache + TextEncoder precision/fusion)..."
        git -C $SrcDir apply $PerfPatch
        if ($LASTEXITCODE -ne 0) { throw "git apply failed" }
    }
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

Write-Host "[irodori-cpu] SDK=$SdkDir"
Write-Host "[irodori-cpu] NDK=$NdkDir"
Write-Host "[irodori-cpu] CMake=$CmakeExe"

# Configure only the static core library target `irodori` for arm64-v8a (API 31, c++_shared, -fPIC)
& $CmakeExe `
    -S $SrcDir `
    -B $BuildDir `
    -G Ninja `
    "-DCMAKE_MAKE_PROGRAM=$NinjaExe" `
    "-DCMAKE_TOOLCHAIN_FILE=$ToolchainFile" `
    "-DANDROID_ABI=arm64-v8a" `
    "-DANDROID_PLATFORM=android-31" `
    "-DANDROID_STL=c++_shared" `
    "-DCMAKE_BUILD_TYPE=Release" `
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

& $CmakeExe --build $BuildDir --target irodori -j
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

$LibPath = Join-Path $BuildDir "libirodori.a"
if (-not (Test-Path $LibPath)) { throw "Expected static library missing: $LibPath" }

New-Item -ItemType Directory -Force -Path (Join-Path $StageDir "lib\arm64-v8a") | Out-Null
Copy-Item -Force $LibPath (Join-Path $StageDir "lib\arm64-v8a\libirodori.a")
Write-Host "[OK] Staged libirodori.a -> $(Join-Path $StageDir 'lib\arm64-v8a\libirodori.a')"
Get-Item (Join-Path $StageDir "lib\arm64-v8a\libirodori.a") | Select-Object Name, Length
