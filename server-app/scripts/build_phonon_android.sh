#!/usr/bin/env bash
# Builds gradium-ai/xn-ptts (`libptts_ffi.so` + `ptts.h`) for Android arm64-v8a
# and stages the artifacts for `server-app` (-PlocalTtsEnablePhonon=true).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
XN_PTTS_DIR="${1:-${ROOT_DIR}/third_party/xn-ptts}"
JNI_OUT="${ROOT_DIR}/src/main/jniLibs/arm64-v8a"
INC_OUT="${ROOT_DIR}/third_party/phonon/include"

if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
  echo "ERROR: ANDROID_NDK_HOME is not set." >&2
  exit 1
fi

if [[ ! -d "${XN_PTTS_DIR}" ]]; then
  echo "Cloning gradium-ai/xn-ptts into ${XN_PTTS_DIR}..."
  git clone --depth 1 https://github.com/gradium-ai/xn-ptts.git "${XN_PTTS_DIR}"
fi

if ! command -v cargo-ndk >/dev/null 2>&1; then
  echo "Installing cargo-ndk..."
  cargo install cargo-ndk
fi

echo "Building libptts_ffi.so for arm64-v8a..."
(
  cd "${XN_PTTS_DIR}"
  cargo ndk -t arm64-v8a -o "${ROOT_DIR}/src/main/jniLibs" build --release -p ptts-ffi
)

mkdir -p "${JNI_OUT}" "${INC_OUT}"
if [[ -f "${XN_PTTS_DIR}/ptts-ffi/include/ptts.h" ]]; then
  cp "${XN_PTTS_DIR}/ptts-ffi/include/ptts.h" "${INC_OUT}/ptts.h"
elif [[ -f "${XN_PTTS_DIR}/ptts-ffi/ptts.h" ]]; then
  cp "${XN_PTTS_DIR}/ptts-ffi/ptts.h" "${INC_OUT}/ptts.h"
fi

echo "[OK] Staged libptts_ffi.so in ${JNI_OUT}"
echo "Next steps:"
echo "  1) Build APK: ./gradlew :server-app:assembleDebug -PlocalTtsEnablePhonon=true"
echo "  2) Download gated model gradium/phonon-40m-ja (CC BY-NC 4.0) via huggingface-cli and push:"
echo "     adb push /path/to/phonon-40m-ja/. /sdcard/Android/data/com.wearai.localtts.server/files/models/phonon-40m-ja/"
