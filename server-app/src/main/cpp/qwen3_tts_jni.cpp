#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef LOCAL_TTS_ENABLE_MNN
#include "llm/llm.hpp"
#endif

namespace {

constexpr const char* kTag = "LocalTtsQwen3JNI";
constexpr int kSampleRate = 24000;
constexpr int kSamplesPerChunk = 1920 * 4; // 4 frames @ 12.5 Hz (~320 ms)

std::string escapeJsonString(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (char c : input) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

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

    // Apply PR #5064-aligned runtime & sampling configuration.
    // 1. Force precision="high" (FP32) to prevent ARM64 FP16 activation overflow on Talker/SpeechDecoder.
    // 2. Force use_mmap=false: Qwen3-TTS loads multiple MNN modules (talker, prompt_embedder,
    //    code_predictor, speech_decoder, speaker_encoder) sharing tmp_path; enabling use_mmap
    //    causes EXTERNAL_WEIGHT_DIR cache collisions that corrupt text_projection weights into gibberish.
    std::string runtimeConfig =
        "{"
        "\"backend_type\":\"" + escapeJsonString(ctx->backend) + "\","
        "\"thread_num\":" + std::to_string(ctx->backend == "opencl" ? 68 : ctx->threads) + ","
        "\"precision\":\"high\","
        "\"memory\":\"low\","
        "\"async\":false,"
        "\"use_mmap\":false,"
        "\"tmp_path\":\"" + escapeJsonString(ctx->gpuCacheDir) + "\","
        "\"sampler_type\":\"mixed\","
        "\"mixed_samplers\":[\"topK\",\"topP\",\"temperature\",\"penalty\"],"
        "\"temperature\":" + std::to_string(ctx->temperature) + ","
        "\"topK\":" + std::to_string(ctx->topK) + ","
        "\"topP\":" + std::to_string(ctx->topP) + ","
        "\"repetition_penalty\":" + std::to_string(ctx->repetitionPenalty) +
        "}";
    ctx->llm->set_config(runtimeConfig);
    if (!ctx->llm->load()) {
        __android_log_print(ANDROID_LOG_ERROR, kTag, "Failed to load MNN Qwen3-TTS model from %s", configPath.c_str());
        return 0;
    }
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
    if (!ctx->llm) return JNI_FALSE;
    // Empty string or a bare CustomVoice speaker token (e.g. "ref_audio", no path separator)
    // delegates speaker selection to omni.cpp's codec_speaker_id / codec_default_speaker_id.
    const bool looksLikeFilePath =
        ctx->refWavPath.find('/') != std::string::npos ||
        ctx->refWavPath.find('\\') != std::string::npos ||
        (ctx->refWavPath.size() >= 4 &&
         ctx->refWavPath.compare(ctx->refWavPath.size() - 4, 4, ".wav") == 0);
    if (ctx->refWavPath.empty() || !looksLikeFilePath) {
        __android_log_print(ANDROID_LOG_INFO, kTag, "Using built-in CustomVoice speaker: '%s'",
                            ctx->refWavPath.empty() ? "<default>" : ctx->refWavPath.c_str());
        return JNI_TRUE;
    }
    std::ifstream refFile(ctx->refWavPath, std::ios::binary);
    if (!refFile.good()) {
        __android_log_print(ANDROID_LOG_ERROR, kTag, "Speaker reference WAV unreadable: %s", ctx->refWavPath.c_str());
        return JNI_FALSE;
    }
    __android_log_print(ANDROID_LOG_INFO, kTag, "Set speaker reference WAV: %s", ctx->refWavPath.c_str());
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
    (void)instructStr;

#ifdef LOCAL_TTS_ENABLE_MNN
    if (!ctx->llm) return -1;

    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onChunkMethod = env->GetMethodID(cbClass, "onChunk", "([BIZ)Z");
    env->DeleteLocalRef(cbClass);
    if (!onChunkMethod) {
        __android_log_print(ANDROID_LOG_ERROR, kTag, "Failed to resolve PcmChunkCallback.onChunk");
        return -2;
    }

    int seq = 0;
    size_t emittedSamples = 0;
    bool cancelled = false;
    bool hadAllocError = false;
    bool hadJniException = false;

    ctx->llm->setWavformCallback([&](const float* data, size_t totalSamples, bool lastFromMnn) -> bool {
        if (cancelled || hadAllocError || hadJniException) {
            return true;
        }
        if (!data || totalSamples == 0) {
            return true;
        }
        for (size_t offset = 0; offset < totalSamples; offset += kSamplesPerChunk) {
            const size_t count = std::min<size_t>(kSamplesPerChunk, totalSamples - offset);
            const bool isLast = lastFromMnn && (offset + count >= totalSamples);

            jbyteArray chunkArray = env->NewByteArray(static_cast<jsize>(count * 2));
            if (!chunkArray) {
                hadAllocError = true;
                return true;
            }

            std::vector<int16_t> pcm16(count);
            for (size_t i = 0; i < count; ++i) {
                float s = data[offset + i];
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

            jboolean keepGoing = env->CallBooleanMethod(
                callback, onChunkMethod, chunkArray, seq++, isLast ? JNI_TRUE : JNI_FALSE);
            env->DeleteLocalRef(chunkArray);
            emittedSamples += count;

            if (env->ExceptionCheck()) {
                hadJniException = true;
                return true;
            }
            if (keepGoing == JNI_FALSE) {
                cancelled = true;
                return true;
            }
        }
        return true;
    });

    const std::string effectiveLang = langStr.empty() ? "auto" : langStr;
    const int effectiveMaxFrames = maxFrames > 0 ? maxFrames : 256;
    const bool ok = ctx->llm->generateTTS(textStr, effectiveLang, effectiveMaxFrames, ctx->refWavPath);
    ctx->llm->setWavformCallback(nullptr);

    if (hadJniException) {
        return -7;
    }
    if (hadAllocError) {
        return -4;
    }
    if (cancelled) {
        return 0;
    }
    if (!ok) {
        __android_log_print(ANDROID_LOG_ERROR, kTag,
                            "MNN Llm::generateTTS failed (lang=%s, maxFrames=%d, ref=%s)",
                            effectiveLang.c_str(), effectiveMaxFrames, ctx->refWavPath.c_str());
        return -5;
    }
    if (emittedSamples == 0) {
        __android_log_print(ANDROID_LOG_ERROR, kTag, "MNN Llm::generateTTS produced 0 audio samples");
        return -6;
    }
    return 0;
#else
    (void)textStr;
    (void)langStr;
    (void)maxFrames;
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
