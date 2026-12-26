param(
    [string]$NdkDir = "$env:LOCALAPPDATA\Android\Sdk\ndk\27.2.12479018",
    [int]$ApiLevel = 31,
    [string]$UpstreamRev = "bb96ae281328cd475a12f19dbeff5b04fd86e46e"
)

$ErrorActionPreference = "Stop"
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$clang = Join-Path $NdkDir "toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android$ApiLevel-clang.cmd"
$ar = Join-Path $NdkDir "toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-ar.exe"

if (-not (Test-Path $clang)) {
    throw "Android NDK clang not found: $clang"
}

$upstreamDir = Join-Path $scriptDir "target\upstream"
if (-not (Test-Path (Join-Path $upstreamDir "crates\tts\Cargo.toml"))) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $upstreamDir) | Out-Null
    git clone --depth 1 https://github.com/simulacra-inc/chibi-runtime.git $upstreamDir
    if ($LASTEXITCODE -ne 0) { throw "git clone chibi-runtime failed" }
    git -C $upstreamDir fetch --depth 1 origin $UpstreamRev
    git -C $upstreamDir checkout $UpstreamRev
}

# Remove serde_json from yomi/Cargo.toml (used only by wasm32 web.rs) so the entire ARM64 build has ZERO crates.io deps and ZERO build.rs scripts.
$yomiCargo = Join-Path $upstreamDir "crates\yomi\Cargo.toml"
$yomiText = Get-Content -Raw $yomiCargo
if ($yomiText -match 'serde_json\.workspace\s*=\s*true') {
    $yomiText = $yomiText -replace '(?m)^serde_json\.workspace\s*=\s*true\r?\n', ''
    Set-Content -NoNewline -Encoding UTF8 -Path $yomiCargo -Value $yomiText
}

$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $clang
$env:AR_aarch64_linux_android = $ar
$env:CC_aarch64_linux_android = $clang
$env:RUSTFLAGS = "-C target-feature=+neon"

Push-Location $scriptDir
try {
    cargo build --release --target aarch64-linux-android
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE"
    }
    $staticLib = Join-Path $scriptDir "target\aarch64-linux-android\release\libchibi_native_core.a"
    $destDir = Join-Path (Split-Path -Parent $scriptDir) "src\main\jniLibs\arm64-v8a"
    New-Item -ItemType Directory -Force -Path $destDir | Out-Null
    $destSo = Join-Path $destDir "libchibi_native_jni.so"
    $jniC = Join-Path $scriptDir "chibi_jni.c"

    & $clang -shared -O2 -fPIC "-Wl,--gc-sections" -s $jniC $staticLib -llog -lm -ldl -o $destSo
    if ($LASTEXITCODE -ne 0) {
        throw "clang link failed with exit code $LASTEXITCODE"
    }
    $sizeKb = [math]::Round((Get-Item $destSo).Length / 1KB, 1)
    Write-Host "Successfully built $destSo ($sizeKb KB)"
} finally {
    Pop-Location
}
