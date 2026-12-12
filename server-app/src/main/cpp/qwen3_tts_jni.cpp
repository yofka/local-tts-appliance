#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef LOCAL_TTS_ENABLE_MNN
#include "llm/llm.hpp"
#include "omni.hpp"
#endif

namespace {

constexpr const char* kTag = "LocalTtsQwen3JNI";
constexpr int kSampleRate = 24000;
constexpr int kSamplesPerChunk = 1920 * 4; // 4 frames @ 12.5 Hz (~320 ms)

struct Qwen3Context {
    std::string modelDir;
    std::string backend;
    std::string gpuCacheDir;
    std::string refWavPath;
    int threads = 4;
    bool useMmap = true;
    float temperature = 0.9f;
    int topK = 50;
    float topP = 1.0f;
    float repetitionPenalty = 1.05f;
    std::mutex synthMutex;
#ifdef LOCAL_TTS_ENABLE_MNN
    std::unique_ptr<MNN::Transformer::Llm> llm;
#endif
};

std::string jstringToStdString(JNIEnv* env, jstring jstr) {
    if (!jstr) return {};
    const char* chars = env->GetStringUTFChars(jstr, nullptr);
    if (!chars) return {};
    std::string out(chars);
    env->ReleaseStringUTFChars(jstr, chars);
    return out;
}

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_Qwen3MnnNativeBridge_nativeIsMnnLinked(
    JNIEnv*,
    jobject
) {
#ifdef LOCAL_TTS_ENABLE_MNN
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jlong JNICALL
Java_com_wearai_localtts_server_engine_Qwen3MnnNativeBridge_nativeInit(
    JNIEnv* env,
    jobject,
    jstring modelDir,
    jstring backend,
    jint threads,
    jstring gpuCacheDir,
    jboolean useMmap,
    jfloat temperature,
    jint topK,
    jfloat topP,
    jfloat repetitionPenalty
) {
    auto ctx = std::make_unique<Qwen3Context>();
    ctx->modelDir = jstringToStdString(env, modelDir);
    ctx->backend = jstringToStdString(env, backend);
    ctx->gpuCacheDir = jstringToStdString(env, gpuCacheDir);
    ctx->threads = threads;
    ctx->useMmap = (useMmap == JNI_TRUE);
    ctx->temperature = temperature;
    ctx->topK = topK;
    ctx->topP = topP;
    ctx->repetitionPenalty = repetitionPenalty;

#ifdef LOCAL_TTS_ENABLE_MNN
    std::string configPath = ctx->modelDir + "/config.json";
    ctx->llm.reset(MNN::Transformer::Llm::createLLM(configPath));
    if (!ctx->llm) {
        __android_log_print(ANDROID_LOG_ERROR, kTag, "Failed to create MNN LLM from %s", configPath.c_str());
        return 0;
    }

    // Apply PR #5064-aligned runtime & sampling configuration to avoid greedy digital silence loops
    std::string runtimeConfig =
        "{"
        "\"backend_type\":\"" + ctx->backend + "\","
        "\"thread_num\":" + std::to_string(ctx->backend == "opencl" ? 68 : ctx->threads) + ","
        "\"precision\":\"low\","
        "\"memory\":\"low\","
        "\"use_mmap\":" + std::string(ctx->useMmap ? "true" : "false") + ","
        "\"tmp_path\":\"" + ctx->gpuCacheDir + "\","
        "\"sampler_type\":\"mixed\","
        "\"mixed_samplers\":[\"topK\",\"topP\",\"temperature\",\"penalty\"],"
        "\"temperature\":" + std::to_string(ctx->temperature) + ","
        "\"topK\":" + std::to_string(ctx->topK) + ","
        "\"topP\":" + std::to_string(ctx->topP) + ","
        "\"repetition_penalty\":" + std::to_string(ctx->repetitionPenalty) +
        "}";
    ctx->llm->set_config(runtimeConfig);
    ctx->llm->load();
    __android_log_print(ANDROID_LOG_INFO, kTag, "Initialized MNN Qwen3-TTS (%s, backend=%s)",
                        ctx->modelDir.c_str(), ctx->backend.c_str());
    return reinterpret_cast<jlong>(ctx.release());
#else
    __android_log_print(ANDROID_LOG_WARN, kTag,
                        "nativeInit called without MNN linkage (LOCAL_TTS_ENABLE_MNN=OFF)");
    return 0;
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_Qwen3MnnNativeBridge_nativeLoadSpeakerReference(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring refWavPath
) {
    if (handle == 0) return JNI_FALSE;
    auto* ctx = reinterpret_cast<Qwen3Context*>(handle);
    std::lock_guard<std::mutex> lock(ctx->synthMutex);
    ctx->refWavPath = jstringToStdString(env, refWavPath);

#ifdef LOCAL_TTS_ENABLE_MNN
    if (!ctx->llm || ctx->refWavPath.empty()) return JNI_FALSE;
    // Pre-cache speaker reference path / embedding in MNN Omni runtime
    std::string refCfg = "{\"ref_audio\":\"" + ctx->refWavPath + "\"}";
    ctx->llm->set_config(refCfg);
    __android_log_print(ANDROID_LOG_INFO, kTag, "Cached speaker reference WAV: %s", ctx->refWavPath.c_str());
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_Qwen3MnnNativeBridge_nativeSynthesizeStream(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring text,
    jstring language,
    jstring styleInstruct,
    jint maxFrames,
    jobject callback
) {
    if (handle == 0 || callback == nullptr) return -1;
    auto* ctx = reinterpret_cast<Qwen3Context*>(handle);
    std::lock_guard<std::mutex> lock(ctx->synthMutex);

    const std::string textStr = jstringToStdString(env, text);
    const std::string langStr = jstringToStdString(env, language);
    const std::string instructStr = jstringToStdString(env, styleInstruct);
    (void)textStr;
    (void)langStr;
    (void)instructStr;
    (void)maxFrames;

#ifdef LOCAL_TTS_ENABLE_MNN
    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onChunkMethod = env->GetMethodID(cbClass, "onChunk", "([BIZ)Z");
    if (!onChunkMethod) {
        __android_log_print(ANDROID_LOG_ERROR, kTag, "Failed to resolve PcmChunkCallback.onChunk");
        return -2;
    }

    auto* omni = dynamic_cast<MNN::Transformer::Omni*>(ctx->llm.get());
    if (!omni) {
        __android_log_print(ANDROID_LOG_ERROR, kTag, "Loaded MNN Llm instance is not an Omni Qwen3-TTS runtime");
        return -3;
    }

    // Configure per-utterance language and max codec frames
    std::string reqCfg =
        "{\"language\":\"" + langStr + "\",\"max_frames\":" + std::to_string(maxFrames) + "}";
    ctx->llm->set_config(reqCfg);

    std::vector<float> waveform;
    omni->generateWavform(textStr, waveform);

    // Stream decoded waveform in fixed PCM16LE chunks with barge-in abort checks
    const size_t totalSamples = waveform.size();
    int seq = 0;
    for (size_t offset = 0; offset < totalSamples; offset += kSamplesPerChunk) {
        const size_t count = std::min<size_t>(kSamplesPerChunk, totalSamples - offset);
        const bool isLast = (offset + count >= totalSamples);

        jbyteArray chunkArray = env->NewByteArray(static_cast<jsize>(count * 2));
        if (!chunkArray) return -4;

        std::vector<int16_t> pcm16(count);
        for (size_t i = 0; i < count; ++i) {
            float s = waveform[offset + i];
            if (s > 1.0f) s = 1.0f;
            if (s < -1.0f) s = -1.0f;
            pcm16[i] = static_cast<int16_t>(std::lrintf(s * 32767.0f));
        }

        env->SetByteArrayRegion(
            chunkArray,
            0,
            static_cast<jsize>(count * 2),
            reinterpret_cast<const jbyte*>(pcm16.data())
        );

        jboolean keepGoing = env->CallBooleanMethod(callback, onChunkMethod, chunkArray, seq++, isLast ? JNI_TRUE : JNI_FALSE);
        env->DeleteLocalRef(chunkArray);

        if (env->ExceptionCheck() || keepGoing == JNI_FALSE) {
            return 0; // Cancelled cleanly by barge-in
        }
    }
    return 0;
#else
    return -100; // MNN not linked
#endif
}

JNIEXPORT void JNICALL
Java_com_wearai_localtts_server_engine_Qwen3MnnNativeBridge_nativeRelease(
    JNIEnv*,
    jobject,
    jlong handle
) {
    if (handle == 0) return;
    auto* ctx = reinterpret_cast<Qwen3Context*>(handle);
    delete ctx;
}

} // extern "C"
