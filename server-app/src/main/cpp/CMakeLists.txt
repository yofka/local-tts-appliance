cmake_minimum_required(VERSION 3.22.1)
project(localtts_qwen3_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(LOCAL_TTS_ENABLE_MNN "Link against prebuilt Alibaba MNN 3.6.2+ (LLM + Audio) for Qwen3-TTS" OFF)

add_library(localtts_qwen3_jni SHARED
    qwen3_tts_jni.cpp
)

find_library(log-lib log)

if(LOCAL_TTS_ENABLE_MNN)
    set(MNN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/mnn/include")
    set(MNN_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

    if(NOT EXISTS "${MNN_INCLUDE_DIR}" OR NOT EXISTS "${MNN_LIB_DIR}/libMNN.so")
        message(FATAL_ERROR
            "LOCAL_TTS_ENABLE_MNN=ON requires MNN headers in ${MNN_INCLUDE_DIR} "
            "and libMNN.so in ${MNN_LIB_DIR}. Run server-app/scripts/build_mnn_android.sh first.")
    endif()

    target_compile_definitions(localtts_qwen3_jni PRIVATE LOCAL_TTS_ENABLE_MNN=1)
    target_include_directories(localtts_qwen3_jni PRIVATE
        "${MNN_INCLUDE_DIR}"
        "${MNN_INCLUDE_DIR}/llm"
    )

    add_library(mnn_core SHARED IMPORTED)
    set_target_properties(mnn_core PROPERTIES IMPORTED_LOCATION "${MNN_LIB_DIR}/libMNN.so")

    add_library(mnn_llm SHARED IMPORTED)
    set_target_properties(mnn_llm PROPERTIES IMPORTED_LOCATION "${MNN_LIB_DIR}/libllm.so")

    target_link_libraries(localtts_qwen3_jni PRIVATE
        mnn_core
        mnn_llm
        ${log-lib}
    )
else()
    target_link_libraries(localtts_qwen3_jni PRIVATE
        ${log-lib}
    )
endif()

option(LOCAL_TTS_ENABLE_PHONON "Link against prebuilt gradium-ai/xn-ptts libptts_ffi.so for Phonon TTS" OFF)

add_library(localtts_phonon_jni SHARED
    phonon_tts_jni.cpp
)
target_link_options(localtts_phonon_jni PRIVATE "-Wl,-z,max-page-size=16384")
target_link_options(localtts_qwen3_jni PRIVATE "-Wl,-z,max-page-size=16384")

if(LOCAL_TTS_ENABLE_PHONON)
    set(PHONON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/phonon/include")
    set(PHONON_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

    if(NOT EXISTS "${PHONON_INCLUDE_DIR}/ptts.h" OR NOT EXISTS "${PHONON_LIB_DIR}/libptts_ffi.so")
        message(FATAL_ERROR
            "LOCAL_TTS_ENABLE_PHONON=ON requires ptts.h in ${PHONON_INCLUDE_DIR} "
            "and libptts_ffi.so in ${PHONON_LIB_DIR}. Run server-app/scripts/build_phonon_android.sh first.")
    endif()

    target_compile_definitions(localtts_phonon_jni PRIVATE LOCAL_TTS_ENABLE_PHONON=1)
    target_include_directories(localtts_phonon_jni PRIVATE "${PHONON_INCLUDE_DIR}")

    add_library(phonon_ffi SHARED IMPORTED)
    set_target_properties(phonon_ffi PROPERTIES IMPORTED_LOCATION "${PHONON_LIB_DIR}/libptts_ffi.so")

    target_link_libraries(localtts_phonon_jni PRIVATE
        phonon_ffi
        ${log-lib}
    )
else()
    target_link_libraries(localtts_phonon_jni PRIVATE
        ${log-lib}
    )
endif()
