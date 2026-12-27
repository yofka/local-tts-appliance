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

    if(NOT EXISTS "${MNN_INCLUDE_DIR}/llm/llm.hpp" OR NOT EXISTS "${MNN_LIB_DIR}/libMNN.so" OR NOT EXISTS "${MNN_LIB_DIR}/libllm.so")
        message(FATAL_ERROR
            "LOCAL_TTS_ENABLE_MNN=ON requires MNN headers in ${MNN_INCLUDE_DIR} "
            "and libMNN.so + libllm.so in ${MNN_LIB_DIR}. Run server-app/scripts/build_mnn_android.ps1 (or .sh) first.")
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
    if(EXISTS "${MNN_LIB_DIR}/libMNN_Express.so")
        add_library(mnn_express SHARED IMPORTED)
        set_target_properties(mnn_express PROPERTIES IMPORTED_LOCATION "${MNN_LIB_DIR}/libMNN_Express.so")
        target_link_libraries(localtts_qwen3_jni PRIVATE mnn_express)
    endif()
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

option(LOCAL_TTS_ENABLE_IRODORI_CPU "Link against prebuilt nyosegawa/irodori-cpu libirodori.a for Irodori-TTS C++ GGUF" OFF)

add_library(localtts_irodori_jni SHARED
    irodori_cpu_jni.cpp
)
target_link_options(localtts_irodori_jni PRIVATE "-Wl,-z,max-page-size=16384")

if(LOCAL_TTS_ENABLE_IRODORI_CPU)
    set(IRODORI_CPU_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/irodori-cpu")
    set(IRODORI_CPU_INCLUDE_DIR "${IRODORI_CPU_ROOT}/src")
    set(IRODORI_CPU_LIB "${IRODORI_CPU_ROOT}/android-arm64/lib/${ANDROID_ABI}/libirodori.a")

    if(NOT EXISTS "${IRODORI_CPU_INCLUDE_DIR}/synthesizer.h" OR NOT EXISTS "${IRODORI_CPU_LIB}")
        message(FATAL_ERROR
            "LOCAL_TTS_ENABLE_IRODORI_CPU=ON requires synthesizer.h in ${IRODORI_CPU_INCLUDE_DIR} "
            "and libirodori.a at ${IRODORI_CPU_LIB}. Run server-app/scripts/build_irodori_cpu_android.ps1 (or .sh) first.")
    endif()

    target_compile_definitions(localtts_irodori_jni PRIVATE LOCAL_TTS_ENABLE_IRODORI_CPU=1)
    target_include_directories(localtts_irodori_jni PRIVATE "${IRODORI_CPU_INCLUDE_DIR}")

    add_library(irodori_cpu_core STATIC IMPORTED)
    set_target_properties(irodori_cpu_core PROPERTIES IMPORTED_LOCATION "${IRODORI_CPU_LIB}")

    target_link_libraries(localtts_irodori_jni PRIVATE
        irodori_cpu_core
        m
        ${log-lib}
    )
else()
    target_link_libraries(localtts_irodori_jni PRIVATE
        ${log-lib}
    )
endif()

option(LOCAL_TTS_ENABLE_NEUTTS "Link against prebuilt neuphonic/neutts libneutts.so for NeuTTS Mini 1" OFF)

add_library(localtts_neutts_jni SHARED
    neutts_mini_jni.cpp
)
target_link_options(localtts_neutts_jni PRIVATE "-Wl,-z,max-page-size=16384")

if(LOCAL_TTS_ENABLE_NEUTTS)
    set(NEUTTS_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/neutts-stage/include")
    set(NEUTTS_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

    if(NOT EXISTS "${NEUTTS_INCLUDE_DIR}/neutts.h" OR NOT EXISTS "${NEUTTS_LIB_DIR}/libneutts.so")
        message(FATAL_ERROR
            "LOCAL_TTS_ENABLE_NEUTTS=ON requires neutts.h in ${NEUTTS_INCLUDE_DIR} "
            "and libneutts.so in ${NEUTTS_LIB_DIR}. Run server-app/scripts/build_neutts_android.ps1 first.")
    endif()

    target_compile_definitions(localtts_neutts_jni PRIVATE LOCAL_TTS_ENABLE_NEUTTS=1)
    target_include_directories(localtts_neutts_jni PRIVATE "${NEUTTS_INCLUDE_DIR}")

    add_library(neutts_core SHARED IMPORTED)
    set_target_properties(neutts_core PROPERTIES IMPORTED_LOCATION "${NEUTTS_LIB_DIR}/libneutts.so")

    target_link_libraries(localtts_neutts_jni PRIVATE
        neutts_core
        ${log-lib}
    )
else()
    target_link_libraries(localtts_neutts_jni PRIVATE
        ${log-lib}
    )
endif()

option(LOCAL_TTS_ENABLE_LLAMACPP "Link against prebuilt ggml-org/llama.cpp (libllama + libmtmd + libggml) for LFM3-Audio / llama-tts" OFF)

add_library(localtts_llamacpp_jni SHARED
    llamacpp_tts_jni.cpp
)
target_link_options(localtts_llamacpp_jni PRIVATE "-Wl,-z,max-page-size=16384")

if(LOCAL_TTS_ENABLE_LLAMACPP)
    set(LLAMACPP_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/llamacpp-stage/include")
    set(LLAMACPP_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

    if(NOT EXISTS "${LLAMACPP_INCLUDE_DIR}/mtmd-helper.h" OR
       NOT EXISTS "${LLAMACPP_LIB_DIR}/libllama.so" OR
       NOT EXISTS "${LLAMACPP_LIB_DIR}/libmtmd.so" OR
       NOT EXISTS "${LLAMACPP_LIB_DIR}/libggml.so" OR
       NOT EXISTS "${LLAMACPP_LIB_DIR}/libggml-base.so")
        message(FATAL_ERROR
            "LOCAL_TTS_ENABLE_LLAMACPP=ON requires headers in ${LLAMACPP_INCLUDE_DIR} "
            "and libllama.so, libmtmd.so, libggml.so, libggml-base.so in ${LLAMACPP_LIB_DIR}. "
            "Run server-app/scripts/build_llamacpp_android.ps1 first.")
    endif()

    target_compile_definitions(localtts_llamacpp_jni PRIVATE LOCAL_TTS_ENABLE_LLAMACPP=1)
    target_include_directories(localtts_llamacpp_jni PRIVATE "${LLAMACPP_INCLUDE_DIR}")

    add_library(llamacpp_ggml_base SHARED IMPORTED)
    set_target_properties(llamacpp_ggml_base PROPERTIES IMPORTED_LOCATION "${LLAMACPP_LIB_DIR}/libggml-base.so")

    add_library(llamacpp_ggml SHARED IMPORTED)
    set_target_properties(llamacpp_ggml PROPERTIES IMPORTED_LOCATION "${LLAMACPP_LIB_DIR}/libggml.so")

    add_library(llamacpp_llama SHARED IMPORTED)
    set_target_properties(llamacpp_llama PROPERTIES IMPORTED_LOCATION "${LLAMACPP_LIB_DIR}/libllama.so")

    add_library(llamacpp_mtmd SHARED IMPORTED)
    set_target_properties(llamacpp_mtmd PROPERTIES IMPORTED_LOCATION "${LLAMACPP_LIB_DIR}/libmtmd.so")

    target_link_libraries(localtts_llamacpp_jni PRIVATE
        llamacpp_mtmd
        llamacpp_llama
        llamacpp_ggml
        llamacpp_ggml_base
        ${log-lib}
    )
else()
    target_link_libraries(localtts_llamacpp_jni PRIVATE
        ${log-lib}
    )
endif()

option(LOCAL_TTS_ENABLE_POKKA "Link against prebuilt bgub/pokka libpokka_ffi.so for Pokka 1.0 / Pokka Mini TTS" OFF)

add_library(localtts_pokka_jni SHARED
    pokka_tts_jni.cpp
)
target_link_options(localtts_pokka_jni PRIVATE "-Wl,-z,max-page-size=16384")

if(LOCAL_TTS_ENABLE_POKKA)
    set(POKKA_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/pokka-stage/include")
    set(POKKA_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

    if(NOT EXISTS "${POKKA_INCLUDE_DIR}/pokka_ffi.h" OR NOT EXISTS "${POKKA_LIB_DIR}/libpokka_ffi.so")
        message(FATAL_ERROR
            "LOCAL_TTS_ENABLE_POKKA=ON requires pokka_ffi.h in ${POKKA_INCLUDE_DIR} "
            "and libpokka_ffi.so in ${POKKA_LIB_DIR}. Run server-app/scripts/build_pokka_android.sh (or .ps1) first.")
    endif()

    target_compile_definitions(localtts_pokka_jni PRIVATE LOCAL_TTS_ENABLE_POKKA=1)
    target_include_directories(localtts_pokka_jni PRIVATE "${POKKA_INCLUDE_DIR}")

    add_library(pokka_ffi SHARED IMPORTED)
    set_target_properties(pokka_ffi PROPERTIES IMPORTED_LOCATION "${POKKA_LIB_DIR}/libpokka_ffi.so")

    target_link_libraries(localtts_pokka_jni PRIVATE
        pokka_ffi
        ${log-lib}
    )
else()
    target_link_libraries(localtts_pokka_jni PRIVATE
        ${log-lib}
    )
endif()
