#!/usr/bin/env bash
set -euo pipefail

# Cross-compiles nyosegawa/irodori-cpu (libirodori.a) for Android arm64-v8a using Android NDK r27+.
# Usage:
#   ./server-app/scripts/build_irodori_cpu_android.sh [NDK_DIR]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
THIRD_PARTY_DIR="${SERVER_APP_DIR}/third_party"
SRC_DIR="${THIRD_PARTY_DIR}/irodori-cpu"
BUILD_DIR="${SRC_DIR}/build-android-arm64"
STAGE_LIB_DIR="${SRC_DIR}/android-arm64/lib/arm64-v8a"

NDK_DIR="${1:-${ANDROID_NDK_HOME:-}}"
if [[ -z "${NDK_DIR}" ]]; then
    SDK_DIR="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
    if [[ -d "${SDK_DIR}/ndk/27.2.12479018" ]]; then
        NDK_DIR="${SDK_DIR}/ndk/27.2.12479018"
    else
        NDK_DIR="$(ls -d "${SDK_DIR}/ndk/"* 2>/dev/null | sort -V | tail -n 1 || true)"
    fi
fi

if [[ -z "${NDK_DIR}" || ! -f "${NDK_DIR}/build/cmake/android.toolchain.cmake" ]]; then
    echo "ERROR: Android NDK not found. Pass NDK_DIR or set ANDROID_NDK_HOME." >&2
    exit 1
fi

mkdir -p "${THIRD_PARTY_DIR}"
if [[ ! -d "${SRC_DIR}/.git" ]]; then
    echo "Cloning https://github.com/nyosegawa/irodori-cpu.git ..."
    git clone --depth 1 https://github.com/nyosegawa/irodori-cpu.git "${SRC_DIR}"
fi

PERF_PATCH="${SCRIPT_DIR}/patches/irodori_cpu_android_perf.patch"
if [[ -f "${PERF_PATCH}" ]] && git -C "${SRC_DIR}" apply --check "${PERF_PATCH}" 2>/dev/null; then
    echo "Applying Android perf patch (resident cache + TextEncoder precision/fusion)..."
    git -C "${SRC_DIR}" apply "${PERF_PATCH}"
fi

cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
    -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="${NDK_DIR}/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-31 \
    -DANDROID_STL=c++_shared \
    -DCMAKE_BUILD_TYPE=Release \
    -DIRODORI_BUILD_TESTS=OFF \
    -DIRODORI_BUILD_TOOLS=OFF \
    -DIRODORI_BUILD_PYTHON=OFF \
    -DIRODORI_FETCH_DEPS=OFF

cmake --build "${BUILD_DIR}" --target irodori --parallel

mkdir -p "${STAGE_LIB_DIR}"
cp -f "${BUILD_DIR}/libirodori.a" "${STAGE_LIB_DIR}/libirodori.a"
echo "Staged ${STAGE_LIB_DIR}/libirodori.a ($(wc -c < "${STAGE_LIB_DIR}/libirodori.a") bytes)"
