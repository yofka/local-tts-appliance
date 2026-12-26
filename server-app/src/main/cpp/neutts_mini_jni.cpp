#include <jni.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef LOCAL_TTS_ENABLE_NEUTTS
#include "neutts.h"
#endif

namespace {

std::string jstringToStdString(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    std::string out(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(s, chars);
    return out;
}

std::string jbyteArrayToStdString(JNIEnv* env, jbyteArray arr) {
    if (!arr) return "";
    const jsize len = env->GetArrayLength(arr);
    if (len <= 0) return "";
    std::string out(static_cast<size_t>(len), '\0');
    env->GetByteArrayRegion(arr, 0, len, reinterpret_cast<jbyte*>(out.data()));
    return out;
}

#ifdef LOCAL_TTS_ENABLE_NEUTTS
struct NeuTtsHandle {
    neutts_model* model = nullptr;
    std::unordered_map<std::string, neutts_voice*> voices;
    std::mutex mu;
    std::string lastError;
};

struct StreamCallbackContext {
    JNIEnv* env;
    jobject callbackObj;
    jmethodID onAudioMethod;
};

extern "C" int neuTtsAudioTrampoline(const float* samples, size_t n_samples, void* user) {
    auto* ctx = static_cast<StreamCallbackContext*>(user);
    if (!ctx || !ctx->env || !ctx->callbackObj || !ctx->onAudioMethod) return 0;
    if (n_samples == 0) return 1;

    jfloatArray arr = ctx->env->NewFloatArray(static_cast<jsize>(n_samples));
    if (!arr) return 0;
    ctx->env->SetFloatArrayRegion(arr, 0, static_cast<jsize>(n_samples), samples);
    const jboolean cont = ctx->env->CallBooleanMethod(ctx->callbackObj, ctx->onAudioMethod, arr);
    ctx->env->DeleteLocalRef(arr);
    if (ctx->env->ExceptionCheck()) {
        ctx->env->ExceptionClear();
        return 0;
    }
    return cont == JNI_TRUE ? 1 : 0;
}

static std::string g_lastGlobalError;
static std::mutex g_globalErrMu;

void setGlobalError(const char* msg) {
    std::lock_guard<std::mutex> lock(g_globalErrMu);
    g_lastGlobalError = msg ? msg : "";
}
#endif

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_NeuTtsNativeBridge_nativeIsNeuTtsLinked(JNIEnv*, jobject) {
#ifdef LOCAL_TTS_ENABLE_NEUTTS
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_NeuTtsNativeBridge_nativeVersion(JNIEnv* env, jobject) {
#ifdef LOCAL_TTS_ENABLE_NEUTTS
    const char* ver = neutts_version();
    return env->NewStringUTF(ver ? ver : "");
#else
    return env->NewStringUTF("unlinked");
#endif
}

JNIEXPORT jlong JNICALL
Java_com_wearai_localtts_server_engine_NeuTtsNativeBridge_nativeInit(
    JNIEnv* env,
    jobject,
    jstring backbonePath,
    jstring decoderPath,
    jstring dataDir,
    jint cpuThreads
) {
#ifdef LOCAL_TTS_ENABLE_NEUTTS
    const std::string backbone = jstringToStdString(env, backbonePath);
    const std::string decoder = jstringToStdString(env, decoderPath);
    const std::string data = jstringToStdString(env, dataDir);

    neutts_options options = neutts_options_default();
    options.n_threads = static_cast<int>(cpuThreads); // <= 0 lets NeuTTS pick device default
    options.data_dir = data.empty() ? nullptr : data.c_str();
    options.neural_engine = NEUTTS_NEURAL_ENGINE_OFF;
    options.telemetry = 0;

    neutts_model* model = nullptr;
    const neutts_status st = neutts_model_open(backbone.c_str(), decoder.c_str(), &options, &model);
    if (st != NEUTTS_OK || !model) {
        setGlobalError(neutts_last_error());
        return 0L;
    }

    auto* handle = new NeuTtsHandle();
    handle->model = model;
    setGlobalError("");
    return reinterpret_cast<jlong>(handle);
#else
    (void)env;
    (void)backbonePath;
    (void)decoderPath;
    (void)dataDir;
    (void)cpuThreads;
    return 0L;
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_NeuTtsNativeBridge_nativeLastError(
    JNIEnv* env,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_NEUTTS
    if (handlePtr != 0L) {
        auto* h = reinterpret_cast<NeuTtsHandle*>(handlePtr);
        std::lock_guard<std::mutex> lock(h->mu);
        if (!h->lastError.empty()) {
            return env->NewStringUTF(h->lastError.c_str());
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_globalErrMu);
        if (!g_lastGlobalError.empty()) {
            return env->NewStringUTF(g_lastGlobalError.c_str());
        }
    }
    const char* err = neutts_last_error();
    return env->NewStringUTF(err ? err : "");
#else
    (void)handlePtr;
    return env->NewStringUTF("LOCAL_TTS_ENABLE_NEUTTS is OFF");
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_NeuTtsNativeBridge_nativeSupportsLanguage(
    JNIEnv* env,
    jobject,
    jlong handlePtr,
    jstring lang
) {
#ifdef LOCAL_TTS_ENABLE_NEUTTS
    auto* h = reinterpret_cast<NeuTtsHandle*>(handlePtr);
    if (!h || !h->model) return JNI_FALSE;
    std::lock_guard<std::mutex> lock(h->mu);
    const std::string langStr = jstringToStdString(env, lang);
    return neutts_supports_language(h->model, langStr.c_str()) ? JNI_TRUE : JNI_FALSE;
#else
    (void)env;
    (void)handlePtr;
    (void)lang;
    return JNI_FALSE;
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_NeuTtsNativeBridge_nativeOpenVoice(
    JNIEnv* env,
    jobject,
    jlong handlePtr,
    jstring voiceKey,
    jstring mtvPath,
    jbyteArray transcriptUtf8,
    jstring lang
) {
#ifdef LOCAL_TTS_ENABLE_NEUTTS
    auto* h = reinterpret_cast<NeuTtsHandle*>(handlePtr);
    if (!h || !h->model) return JNI_FALSE;
    std::lock_guard<std::mutex> lock(h->mu);

    const std::string key = jstringToStdString(env, voiceKey);
    const std::string path = jstringToStdString(env, mtvPath);
    const std::string transcript = jbyteArrayToStdString(env, transcriptUtf8);
    const std::string langStr = jstringToStdString(env, lang);

    auto existing = h->voices.find(key);
    if (existing != h->voices.end()) {
        if (existing->second) {
            neutts_voice_close(existing->second);
        }
        h->voices.erase(existing);
    }

    neutts_voice* voice = nullptr;
    const neutts_status st = neutts_voice_open(
        h->model,
        path.c_str(),
        transcript.c_str(),
        langStr.c_str(),
        &voice
    );
    if (st != NEUTTS_OK || !voice) {
        const char* err = neutts_last_error();
        h->lastError = err ? err : "neutts_voice_open failed";
        return JNI_FALSE;
    }
    h->voices[key] = voice;
    h->lastError.clear();
    return JNI_TRUE;
#else
    (void)env;
    (void)handlePtr;
    (void)voiceKey;
    (void)mtvPath;
    (void)transcriptUtf8;
    (void)lang;
    return JNI_FALSE;
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_NeuTtsNativeBridge_nativeCreateVoice(
    JNIEnv* env,
    jobject,
    jlong handlePtr,
    jstring encoderPath,
    jfloatArray samples,
    jint sampleRate,
    jbyteArray transcriptUtf8,
    jstring lang,
    jstring outMtvPath
) {
#ifdef LOCAL_TTS_ENABLE_NEUTTS
    auto* h = reinterpret_cast<NeuTtsHandle*>(handlePtr);
    if (!h || !h->model || !samples) return -1;
    std::lock_guard<std::mutex> lock(h->mu);

    const std::string encoder = jstringToStdString(env, encoderPath);
    const std::string transcript = jbyteArrayToStdString(env, transcriptUtf8);
    const std::string langStr = jstringToStdString(env, lang);
    const std::string outPath = jstringToStdString(env, outMtvPath);

    const jsize n = env->GetArrayLength(samples);
    if (n <= 0) {
        h->lastError = "Empty reference audio samples";
        return -1;
    }
    std::vector<float> pcm(static_cast<size_t>(n));
    env->GetFloatArrayRegion(samples, 0, n, pcm.data());

    uint32_t warnings = 0;
    const neutts_status st = neutts_voice_create_ex(
        h->model,
        encoder.c_str(),
        pcm.data(),
        pcm.size(),
        static_cast<int>(sampleRate),
        transcript.c_str(),
        langStr.c_str(),
        outPath.c_str(),
        &warnings
    );
    if (st != NEUTTS_OK) {
        const char* err = neutts_last_error();
        h->lastError = err ? err : "neutts_voice_create_ex failed";
        return -1;
    }
    h->lastError.clear();
    return static_cast<jint>(warnings);
#else
    (void)env;
    (void)handlePtr;
    (void)encoderPath;
    (void)samples;
    (void)sampleRate;
    (void)transcriptUtf8;
    (void)lang;
    (void)outMtvPath;
    return -1;
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_NeuTtsNativeBridge_nativeSynthesizeStream(
    JNIEnv* env,
    jobject,
    jlong handlePtr,
    jstring voiceKey,
    jbyteArray textUtf8,
    jstring lang,
    jlong seed,
    jobject callback
) {
#ifdef LOCAL_TTS_ENABLE_NEUTTS
    auto* h = reinterpret_cast<NeuTtsHandle*>(handlePtr);
    if (!h || !h->model || !callback) return -1;
    std::lock_guard<std::mutex> lock(h->mu);

    const std::string key = jstringToStdString(env, voiceKey);
    auto it = h->voices.find(key);
    if (it == h->voices.end() || !it->second) {
        h->lastError = "Voice not opened: " + key;
        return -2;
    }

    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onAudio = env->GetMethodID(cbClass, "onAudio", "([F)Z");
    if (!onAudio) {
        h->lastError = "FloatChunkCallback.onAudio([F)Z not found";
        return -3;
    }

    const std::string text = jbyteArrayToStdString(env, textUtf8);
    const std::string langStr = jstringToStdString(env, lang);

    StreamCallbackContext ctx{env, callback, onAudio};
    const neutts_status st = neutts_synthesize_stream(
        h->model,
        it->second,
        text.c_str(),
        langStr.c_str(),
        static_cast<uint64_t>(seed),
        neuTtsAudioTrampoline,
        &ctx,
        nullptr
    );
    if (st != NEUTTS_OK) {
        const char* err = neutts_last_error();
        h->lastError = err ? err : "neutts_synthesize_stream failed";
        return -static_cast<jint>(st);
    }
    h->lastError.clear();
    return 0;
#else
    (void)env;
    (void)handlePtr;
    (void)voiceKey;
    (void)textUtf8;
    (void)lang;
    (void)seed;
    (void)callback;
    return -1;
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_NeuTtsNativeBridge_nativeSampleRate(JNIEnv*, jobject) {
#ifdef LOCAL_TTS_ENABLE_NEUTTS
    return NEUTTS_SAMPLE_RATE;
#else
    return 24000;
#endif
}

JNIEXPORT void JNICALL
Java_com_wearai_localtts_server_engine_NeuTtsNativeBridge_nativeRelease(
    JNIEnv*,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_NEUTTS
    auto* h = reinterpret_cast<NeuTtsHandle*>(handlePtr);
    if (!h) return;
    {
        std::lock_guard<std::mutex> lock(h->mu);
        for (auto& kv : h->voices) {
            if (kv.second) {
                neutts_voice_close(kv.second);
            }
        }
        h->voices.clear();
        if (h->model) {
            neutts_model_close(h->model);
            h->model = nullptr;
        }
    }
    delete h;
#else
    (void)handlePtr;
#endif
}

} // extern "C"
