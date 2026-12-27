# Builds bgub/pokka (`libpokka_ffi.so` + `pokka_ffi.h`) for Android arm64-v8a on Windows
# and stages the artifacts for `server-app` (-PlocalTtsEnablePokka=true).
param(
    [string]$PokkaDir = "",
    [int]$ApiLevel = 31,
    [string]$Arm64Features = "+dotprod,+fp16"
)

$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($PokkaDir)) {
    $PokkaDir = Join-Path $RootDir "third_party\pokka"
}
$FfiDir = Join-Path $RootDir "native\pokka-ffi"
$JniOut = Join-Path $RootDir "src\main\jniLibs\arm64-v8a"
$IncOut = Join-Path $RootDir "third_party\pokka-stage\include"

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

$clang = Join-Path $env:ANDROID_NDK_HOME "toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android$ApiLevel-clang.cmd"
$ar = Join-Path $env:ANDROID_NDK_HOME "toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-ar.exe"
if (-not (Test-Path $clang)) {
    throw "Android NDK clang not found: $clang"
}

if (-not (Test-Path (Join-Path $PokkaDir "rust\pokka-core\Cargo.toml"))) {
    Write-Host "Cloning bgub/pokka into $PokkaDir..."
    if (Test-Path $PokkaDir) { Remove-Item -Recurse -Force $PokkaDir }
    New-Item -ItemType Directory -Force -Path (Split-Path $PokkaDir -Parent) | Out-Null
    git clone --depth 1 https://github.com/bgub/pokka.git $PokkaDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

rustup target add aarch64-linux-android | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $clang
$env:CC_aarch64_linux_android = $clang
$env:AR_aarch64_linux_android = $ar
$featureArg = if ([string]::IsNullOrWhiteSpace($Arm64Features)) { "" } else { " -C target-feature=$Arm64Features" }
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = "-C strip=symbols -C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-soname,libpokka_ffi.so -C target-cpu=generic$featureArg"
Remove-Item Env:\RUSTFLAGS -ErrorAction SilentlyContinue
Remove-Item Env:\CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue

Write-Host "Building libpokka_ffi.so for arm64-v8a using NDK=$env:ANDROID_NDK_HOME..."
Push-Location $FfiDir
try {
    cargo build --release --target aarch64-linux-android
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

$targetBase = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $FfiDir "target" }
$builtSo = Join-Path $targetBase "aarch64-linux-android\release\libpokka_ffi.so"
if (-not (Test-Path $builtSo)) {
    throw "Expected built library at $builtSo"
}

New-Item -ItemType Directory -Force -Path $JniOut, $IncOut | Out-Null
Copy-Item -Force $builtSo (Join-Path $JniOut "libpokka_ffi.so")
Copy-Item -Force (Join-Path $FfiDir "include\pokka_ffi.h") (Join-Path $IncOut "pokka_ffi.h")

Get-Item (Join-Path $JniOut "libpokka_ffi.so"), (Join-Path $IncOut "pokka_ffi.h") | Format-Table Name, Length, LastWriteTime
Write-Host "[OK] Staged libpokka_ffi.so and pokka_ffi.h"
Write-Host "Next step: .\gradlew.bat :server-app:assembleDebug -PlocalTtsEnableNative=true -PlocalTtsEnablePokka=true"
