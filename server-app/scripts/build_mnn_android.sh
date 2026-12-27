#!/usr/bin/env bash
# Cross-compile Alibaba MNN (3.6.2+ including PR #5064 Qwen3-TTS EOS/sampling fixes)
# for Android arm64-v8a (Galaxy S26 Ultra / Snapdragon 8 Elite Gen 5) and install
# libraries + headers into server-app/src/main/{jniLibs,cpp/third_party/mnn}.
#
# Usage:
#   ANDROID_NDK_HOME=/opt/android-sdk/ndk/27.2.12479018 ./server-app/scripts/build_mnn_android.sh
#   ENABLE_QNN=ON QNN_SDK_ROOT=/path/to/qairt ./server-app/scripts/build_mnn_android.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MNN_REPO_URL="${MNN_REPO_URL:-https://github.com/alibaba/MNN.git}"
# Pin to MNN master / tag >= 3.6.2 containing PR #5064 (Oct/Nov 2026+)
MNN_REF="${MNN_REF:-master}"
ANDROID_ABI="${ANDROID_ABI:-arm64-v8a}"
ANDROID_PLATFORM="${ANDROID_PLATFORM:-android-31}"
ENABLE_QNN="${ENABLE_QNN:-OFF}"

NDK_DIR="${ANDROID_NDK_HOME:-}"
if [[ -z "${NDK_DIR}" ]]; then
  NDK_BASE="${ANDROID_HOME:-/opt/android-sdk}/ndk"
  if [[ -d "${NDK_BASE}" ]]; then
    NDK_DIR="$(find "${NDK_BASE}" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
  fi
fi

if [[ -z "${NDK_DIR}" || ! -f "${NDK_DIR}/build/cmake/android.toolchain.cmake" ]]; then
  echo "[ERROR] Android NDK not found. Set ANDROID_NDK_HOME or install via sdkmanager \"ndk;27.2.12479018\"." >&2
  exit 1
fi

WORK_DIR="${ROOT_DIR}/third_party/mnn-src"
BUILD_DIR="${ROOT_DIR}/third_party/mnn-build-${ANDROID_ABI}"
JNILIBS_DIR="${ROOT_DIR}/server-app/src/main/jniLibs/${ANDROID_ABI}"
HDR_DIR="${ROOT_DIR}/server-app/src/main/cpp/third_party/mnn/include"

mkdir -p "${ROOT_DIR}/third_party" "${JNILIBS_DIR}" "${HDR_DIR}/llm"

if [[ ! -d "${WORK_DIR}/.git" ]]; then
  echo "=== Cloning Alibaba MNN (${MNN_REF}) ==="
  git clone --depth=1 --branch "${MNN_REF}" "${MNN_REPO_URL}" "${WORK_DIR}"
else
  echo "=== Using existing MNN checkout at ${WORK_DIR} ==="
fi

PR5064_PATCH="${ROOT_DIR}/server-app/scripts/patches/mnn_qwen3_tts_pr5064.patch"
if [[ -f "${PR5064_PATCH}" && -f "${WORK_DIR}/transformers/llm/engine/src/omni.cpp" ]]; then
  if ! grep -q "codec_default_speaker_id" "${WORK_DIR}/transformers/llm/engine/src/omni.cpp"; then
    echo "=== Applying Qwen3-TTS PR #5064 + 1.7B CustomVoice patch (${PR5064_PATCH}) ==="
    git -C "${WORK_DIR}" apply --whitespace=nowarn "${PR5064_PATCH}" || echo "[WARN] PR #5064 / 1.7B CustomVoice patch skipped (may already be upstream)"
  else
    echo "[mnn] Qwen3-TTS PR #5064 + 1.7B CustomVoice fix already present in ${WORK_DIR}"
  fi
fi

EXPORT_1B7_PATCH="${ROOT_DIR}/server-app/scripts/patches/mnn_qwen3_tts_1b7_export.patch"
if [[ -f "${EXPORT_1B7_PATCH}" && -f "${WORK_DIR}/transformers/llm/export/utils/talker.py" ]]; then
  if ! grep -q "non_streaming_mode" "${WORK_DIR}/transformers/llm/export/utils/talker.py"; then
    echo "=== Applying Qwen3-TTS 1.7B CustomVoice export patch (${EXPORT_1B7_PATCH}) ==="
    git -C "${WORK_DIR}" apply --whitespace=nowarn "${EXPORT_1B7_PATCH}" || echo "[WARN] 1.7B CustomVoice export patch skipped"
  fi
fi

QNN_FLAGS=()
if [[ "${ENABLE_QNN}" == "ON" ]]; then
  QNN_FLAGS+=(-DMNN_QNN=ON -DMNN_WITH_PLUGIN=ON)
fi

echo "=== Configuring MNN for Android ${ANDROID_ABI} (${ANDROID_PLATFORM}) ==="
cmake -S "${WORK_DIR}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="${NDK_DIR}/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI="${ANDROID_ABI}" \
  -DANDROID_PLATFORM="${ANDROID_PLATFORM}" \
  -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release \
  -DMNN_BUILD_SHARED_LIBS=ON \
  -DMNN_BUILD_LLM=ON \
  -DMNN_BUILD_LLM_OMNI=ON \
  -DMNN_BUILD_AUDIO=ON \
  -DMNN_LOW_MEMORY=ON \
  -DMNN_SUPPORT_TRANSFORMER_FUSE=ON \
  -DMNN_ARM82=ON \
  -DMNN_OPENCL=ON \
  -DMNN_SEP_BUILD=OFF \
  "${QNN_FLAGS[@]}"

echo "=== Building MNN LLM + Audio ==="
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo "=== Copying shared libraries and headers into server-app ==="
find "${BUILD_DIR}" -maxdepth 4 -name "libMNN*.so" -o -name "libllm.so" -o -name "libmnn_audio.so" | while read -r lib; do
  cp -v "${lib}" "${JNILIBS_DIR}/"
done

cp -r "${WORK_DIR}/include/MNN" "${HDR_DIR}/"
cp -r "${WORK_DIR}/transformers/llm/engine/include/llm/"* "${HDR_DIR}/llm/" || true
cp -f "${WORK_DIR}/transformers/llm/engine/src/omni.hpp" "${HDR_DIR}/" || true

echo ""
echo "[OK] MNN Android libraries installed to ${JNILIBS_DIR}"
echo "Build APK with MNN linked:"
echo "  ./gradlew :server-app:assembleDebug -PlocalTtsEnableNative=true -PlocalTtsEnableMnn=true"
