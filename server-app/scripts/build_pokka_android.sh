#!/usr/bin/env bash
# Builds bgub/pokka (`libpokka_ffi.so` + `pokka_ffi.h`) for Android arm64-v8a (NEON + DotProd)
# and stages artifacts for `server-app` (-PlocalTtsEnablePokka=true).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
POKKA_DIR="${POKKA_DIR:-${ROOT_DIR}/third_party/pokka}"
FFI_DIR="${ROOT_DIR}/native/pokka-ffi"
JNI_OUT="${ROOT_DIR}/src/main/jniLibs/arm64-v8a"
INC_OUT="${ROOT_DIR}/third_party/pokka-stage/include"
API_LEVEL="${ANDROID_API_LEVEL:-31}"
ARM64_FEATURES="${ARM64_FEATURES:-+dotprod,+fp16}"

if [ -z "${ANDROID_NDK_HOME:-}" ] || [ ! -d "${ANDROID_NDK_HOME}" ]; then
  SDK_DIR="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-/usr/local/lib/android/sdk}}"
  if [ -d "${SDK_DIR}/ndk" ]; then
    ANDROID_NDK_HOME="$(find "${SDK_DIR}/ndk" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
    export ANDROID_NDK_HOME
  fi
fi

if [ -z "${ANDROID_NDK_HOME:-}" ] || [ ! -d "${ANDROID_NDK_HOME}" ]; then
  echo "ERROR: ANDROID_NDK_HOME is not set and no NDK was found." >&2
  exit 1
fi

HOST_TAG="linux-x86_64"
if [ "$(uname -s)" = "Darwin" ]; then
  HOST_TAG="darwin-x86_64"
fi
TOOLCHAIN_BIN="${ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/${HOST_TAG}/bin"
CLANG="${TOOLCHAIN_BIN}/aarch64-linux-android${API_LEVEL}-clang"
AR="${TOOLCHAIN_BIN}/llvm-ar"

if [ ! -x "${CLANG}" ]; then
  echo "ERROR: Android NDK clang not found at ${CLANG}" >&2
  exit 1
fi

if [ ! -f "${POKKA_DIR}/rust/pokka-core/Cargo.toml" ]; then
  echo "Cloning bgub/pokka into ${POKKA_DIR}..."
  rm -rf "${POKKA_DIR}"
  mkdir -p "$(dirname "${POKKA_DIR}")"
  git clone --depth 1 https://github.com/bgub/pokka.git "${POKKA_DIR}"
fi

rustup target add aarch64-linux-android >/dev/null

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${CLANG}"
export CC_aarch64_linux_android="${CLANG}"
export AR_aarch64_linux_android="${AR}"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C strip=symbols -C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-soname,libpokka_ffi.so -C target-cpu=generic -C target-feature=${ARM64_FEATURES}"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

echo "Building libpokka_ffi.so for arm64-v8a using NDK=${ANDROID_NDK_HOME}..."
(
  cd "${FFI_DIR}"
  cargo build --release --target aarch64-linux-android
)

TARGET_BASE="${CARGO_TARGET_DIR:-${FFI_DIR}/target}"
BUILT_SO="${TARGET_BASE}/aarch64-linux-android/release/libpokka_ffi.so"
if [ ! -f "${BUILT_SO}" ]; then
  echo "ERROR: Expected built library at ${BUILT_SO}" >&2
  exit 1
fi

mkdir -p "${JNI_OUT}" "${INC_OUT}"
cp -f "${BUILT_SO}" "${JNI_OUT}/libpokka_ffi.so"
cp -f "${FFI_DIR}/include/pokka_ffi.h" "${INC_OUT}/pokka_ffi.h"

ls -lh "${JNI_OUT}/libpokka_ffi.so" "${INC_OUT}/pokka_ffi.h"
echo "[OK] Staged libpokka_ffi.so and pokka_ffi.h"
