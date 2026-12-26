#!/usr/bin/env bash
# Builds gradium-ai/xn-ptts (`libptts_ffi.so` + `ptts.h`) for Android arm64-v8a
# and stages the artifacts for `server-app` (-PlocalTtsEnablePhonon=true).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
XN_PTTS_DIR="${1:-${ROOT_DIR}/third_party/xn-ptts}"
JNI_OUT="${ROOT_DIR}/src/main/jniLibs/arm64-v8a"
INC_OUT="${ROOT_DIR}/third_party/phonon/include"

if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
  if [[ -n "${ANDROID_HOME:-}" && -d "${ANDROID_HOME}/ndk" ]]; then
    ANDROID_NDK_HOME="$(find "${ANDROID_HOME}/ndk" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
    export ANDROID_NDK_HOME
  fi
fi

if [[ -z "${ANDROID_NDK_HOME:-}" || ! -d "${ANDROID_NDK_HOME}" ]]; then
  echo "ERROR: ANDROID_NDK_HOME is not set or does not exist." >&2
  exit 1
fi

if [[ ! -f "${XN_PTTS_DIR}/Cargo.toml" ]]; then
  echo "Cloning gradium-ai/xn-ptts into ${XN_PTTS_DIR}..."
  rm -rf "${XN_PTTS_DIR}"
  mkdir -p "$(dirname "${XN_PTTS_DIR}")"
  git clone --depth 1 https://github.com/gradium-ai/xn-ptts.git "${XN_PTTS_DIR}"
fi

if ! command -v cargo-ndk >/dev/null 2>&1; then
  echo "Installing cargo-ndk..."
  cargo install --locked cargo-ndk
fi

rustup target add aarch64-linux-android >/dev/null

# Match upstream gradium-ai/xn-ptts/android/build.sh:
# - Override .cargo/config.toml's target-cpu=native for cross-compilation
# - Enable ARMv8.2 dotprod + fp16 for fast q8_0 kernels (set ARM64_FEATURES= for older CPUs)
# - Strip symbols (preserving exported ptts_* C symbols) and align to 16 KB pages for Android 15+
ARM64_FEATURES="${ARM64_FEATURES-+dotprod,+fp16}"
COMMON_FLAGS="-C strip=symbols -C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-soname,libptts_ffi.so"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="${COMMON_FLAGS} -C target-cpu=generic${ARM64_FEATURES:+ -C target-feature=${ARM64_FEATURES}}"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

echo "Building libptts_ffi.so for arm64-v8a using NDK=${ANDROID_NDK_HOME}..."
mkdir -p "${JNI_OUT}" "${INC_OUT}"
rm -f "${JNI_OUT}/libptts_ffi.so"
(
  cd "${XN_PTTS_DIR}"
  cargo ndk -t arm64-v8a -o "${ROOT_DIR}/src/main/jniLibs" build --release -p ptts-ffi
)

if [[ -f "${XN_PTTS_DIR}/ptts-ffi/include/ptts.h" ]]; then
  cp "${XN_PTTS_DIR}/ptts-ffi/include/ptts.h" "${INC_OUT}/ptts.h"
elif [[ -f "${XN_PTTS_DIR}/ptts-ffi/ptts.h" ]]; then
  cp "${XN_PTTS_DIR}/ptts-ffi/ptts.h" "${INC_OUT}/ptts.h"
else
  echo "ERROR: ptts.h not found in ${XN_PTTS_DIR}/ptts-ffi" >&2
  exit 1
fi

ls -lh "${JNI_OUT}/libptts_ffi.so" "${INC_OUT}/ptts.h"
echo "[OK] Staged libptts_ffi.so in ${JNI_OUT} and ptts.h in ${INC_OUT}"
echo "Next step: ./gradlew :server-app:assembleDebug -PlocalTtsEnableNative=true -PlocalTtsEnablePhonon=true"
