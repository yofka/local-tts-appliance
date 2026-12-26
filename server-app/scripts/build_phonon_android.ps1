# Builds gradium-ai/xn-ptts (`libptts_ffi.so` + `ptts.h`) for Android arm64-v8a on Windows
# and stages the artifacts for `server-app` (-PlocalTtsEnablePhonon=true).
param(
    [string]$XnPttsDir = "",
    [string]$Arm64Features = "+dotprod,+fp16"
)

$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($XnPttsDir)) {
    $XnPttsDir = Join-Path $RootDir "third_party\xn-ptts"
}
$JniBase = Join-Path $RootDir "src\main\jniLibs"
$JniOut = Join-Path $JniBase "arm64-v8a"
$IncOut = Join-Path $RootDir "third_party\phonon\include"

$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if (Test-Path $cargoBin) {
    $env:PATH = "$cargoBin;$env:PATH"
}

if (-not $env:ANDROID_NDK_HOME -or -not (Test-Path $env:ANDROID_NDK_HOME)) {
    $sdkDir = $env:ANDROID_HOME
    if (-not $sdkDir) {
        $localProps = Join-Path (Split-Path $RootDir -Parent) "local.properties"
        if (Test-Path $localProps) {
            $line = Get-Content $localProps | Where-Object { $_ -match "^sdk\.dir=" } | Select-Object -First 1
            if ($line) {
                $sdkDir = ($line -replace "^sdk\.dir=", "") -replace "\\\\", "\" -replace "\\:", ":"
            }
        }
    }
    if (-not $sdkDir) {
        $sdkDir = Join-Path $env:LOCALAPPDATA "Android\Sdk"
    }
    $ndkParent = Join-Path $sdkDir "ndk"
    if (Test-Path $ndkParent) {
        $latestNdk = Get-ChildItem -Directory $ndkParent | Sort-Object Name | Select-Object -Last 1
        if ($latestNdk) {
            $env:ANDROID_NDK_HOME = $latestNdk.FullName
        }
    }
}

if (-not $env:ANDROID_NDK_HOME -or -not (Test-Path $env:ANDROID_NDK_HOME)) {
    throw "ANDROID_NDK_HOME is not set and no Android NDK was found under SDK\ndk."
}

if (-not (Test-Path (Join-Path $XnPttsDir "Cargo.toml"))) {
    Write-Host "Cloning gradium-ai/xn-ptts into $XnPttsDir..."
    if (Test-Path $XnPttsDir) { Remove-Item -Recurse -Force $XnPttsDir }
    New-Item -ItemType Directory -Force -Path (Split-Path $XnPttsDir -Parent) | Out-Null
    git clone --depth 1 https://github.com/gradium-ai/xn-ptts.git $XnPttsDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not (Get-Command cargo-ndk -ErrorAction SilentlyContinue)) {
    Write-Host "Installing cargo-ndk..."
    cargo install --locked cargo-ndk
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

rustup target add aarch64-linux-android | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$commonFlags = "-C strip=symbols -C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-soname,libptts_ffi.so"
$featureArg = if ([string]::IsNullOrWhiteSpace($Arm64Features)) { "" } else { " -C target-feature=$Arm64Features" }
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = "$commonFlags -C target-cpu=generic$featureArg"
Remove-Item Env:\RUSTFLAGS -ErrorAction SilentlyContinue
Remove-Item Env:\CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue

New-Item -ItemType Directory -Force -Path $JniOut, $IncOut | Out-Null
Remove-Item -Force (Join-Path $JniOut "libptts_ffi.so") -ErrorAction SilentlyContinue

Write-Host "Building libptts_ffi.so for arm64-v8a using NDK=$env:ANDROID_NDK_HOME..."
Push-Location $XnPttsDir
try {
    cargo ndk -t arm64-v8a -o $JniBase build --release -p ptts-ffi
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

$headerCandidates = @(
    (Join-Path $XnPttsDir "ptts-ffi\include\ptts.h"),
    (Join-Path $XnPttsDir "ptts-ffi\ptts.h")
)
$headerSrc = $headerCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $headerSrc) {
    throw "ptts.h not found in $XnPttsDir\ptts-ffi"
}
Copy-Item -Force $headerSrc (Join-Path $IncOut "ptts.h")

Get-Item (Join-Path $JniOut "libptts_ffi.so"), (Join-Path $IncOut "ptts.h") | Format-Table Name, Length, LastWriteTime
Write-Host "[OK] Staged libptts_ffi.so and ptts.h"
Write-Host "Next step: .\gradlew.bat :server-app:assembleDebug -PlocalTtsEnableNative=true -PlocalTtsEnablePhonon=true"
