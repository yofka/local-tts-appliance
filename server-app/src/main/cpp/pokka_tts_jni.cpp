#include <jni.h>
#include <cstdlib>
#include <string>

#ifdef LOCAL_TTS_ENABLE_POKKA
extern "C" {
#include "pokka_ffi.h"
}
#endif

namespace {

struct CallbackContext {
    JNIEnv* env;
    jobject callbackObj;
    jmethodID onAudioMethod;
};

#ifdef LOCAL_TTS_ENABLE_POKKA
extern "C" bool pokkaAudioTrampoline(const float* pcm, size_t n, void* userData) {
    auto* ctx = static_cast<CallbackContext*>(userData);
    if (!ctx || !ctx->env || !ctx->callbackObj || !ctx->onAudioMethod) return false;
    jfloatArray arr = ctx->env->NewFloatArray(static_cast<jsize>(n));
    if (!arr) return false;
    ctx->env->SetFloatArrayRegion(arr, 0, static_cast<jsize>(n), pcm);
    jboolean cont = ctx->env->CallBooleanMethod(ctx->callbackObj, ctx->onAudioMethod, arr);
    ctx->env->DeleteLocalRef(arr);
    if (ctx->env->ExceptionCheck()) {
        ctx->env->ExceptionClear();
        return false;
    }
    return cont == JNI_TRUE;
}
#endif

std::string jstringToStdString(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    std::string out(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(s, chars);
    return out;
}

thread_local std::string gLastInitError;

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeIsPokkaLinked(JNIEnv*, jobject) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeVersion(JNIEnv* env, jobject) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    const char* v = pokka_version();
    return env->NewStringUTF(v ? v : "");
#else
    return env->NewStringUTF("stub");
#endif
}

JNIEXPORT jlong JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeInit(
    JNIEnv* env,
    jobject,
    jstring modelDir,
    jint cpuThreads
) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    gLastInitError.clear();
    std::string dir = jstringToStdString(env, modelDir);
    char* errPtr = nullptr;
    PokkaHandle* h = pokka_new(dir.c_str(), static_cast<int>(cpuThreads), &errPtr);
    if (errPtr) {
        gLastInitError = errPtr;
        pokka_free_string(errPtr);
    }
    return reinterpret_cast<jlong>(h);
#else
    (void)env;
    (void)modelDir;
    (void)cpuThreads;
    gLastInitError = "LOCAL_TTS_ENABLE_POKKA is OFF";
    return 0L;
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeLastError(
    JNIEnv* env,
    jobject,
    jlong handle
) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    if (handle == 0L) {
        return env->NewStringUTF(gLastInitError.c_str());
    }
    const auto* h = reinterpret_cast<const PokkaHandle*>(handle);
    const char* err = pokka_last_error(h);
    return env->NewStringUTF(err ? err : "");
#else
    (void)handle;
    return env->NewStringUTF("LOCAL_TTS_ENABLE_POKKA is OFF");
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeSampleRate(
    JNIEnv*,
    jobject,
    jlong handle
) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    const auto* h = reinterpret_cast<const PokkaHandle*>(handle);
    return h ? static_cast<jint>(pokka_sample_rate(h)) : 24000;
#else
    (void)handle;
    return 24000;
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeModelVersion(
    JNIEnv* env,
    jobject,
    jlong handle
) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    const auto* h = reinterpret_cast<const PokkaHandle*>(handle);
    if (!h) return env->NewStringUTF("");
    char* raw = pokka_model_version(h);
    std::string out(raw ? raw : "");
    if (raw) pokka_free_string(raw);
    return env->NewStringUTF(out.c_str());
#else
    (void)handle;
    return env->NewStringUTF("");
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeHasMimiEncoder(
    JNIEnv*,
    jobject,
    jlong handle
) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    const auto* h = reinterpret_cast<const PokkaHandle*>(handle);
    return (h && pokka_has_mimi_encoder(h)) ? JNI_TRUE : JNI_FALSE;
#else
    (void)handle;
    return JNI_FALSE;
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeVoicesJson(
    JNIEnv* env,
    jobject,
    jlong handle
) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    const auto* h = reinterpret_cast<const PokkaHandle*>(handle);
    if (!h) return env->NewStringUTF("[]");
    char* raw = pokka_voices_json(h);
    std::string out(raw ? raw : "[]");
    if (raw) pokka_free_string(raw);
    return env->NewStringUTF(out.c_str());
#else
    (void)handle;
    return env->NewStringUTF("[]");
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeAddVoiceSafetensors(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring voiceId,
    jstring safetensorsPath
) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    auto* h = reinterpret_cast<PokkaHandle*>(handle);
    if (!h) return JNI_FALSE;
    std::string id = jstringToStdString(env, voiceId);
    std::string path = jstringToStdString(env, safetensorsPath);
    return pokka_add_voice_safetensors(h, id.c_str(), path.c_str()) ? JNI_TRUE : JNI_FALSE;
#else
    (void)env;
    (void)handle;
    (void)voiceId;
    (void)safetensorsPath;
    return JNI_FALSE;
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeEncodeVoiceWav(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring voiceId,
    jstring wavPath,
    jstring outSafetensorsPath
) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    auto* h = reinterpret_cast<PokkaHandle*>(handle);
    if (!h) return JNI_FALSE;
    std::string id = jstringToStdString(env, voiceId);
    std::string wav = jstringToStdString(env, wavPath);
    std::string out = jstringToStdString(env, outSafetensorsPath);
    return pokka_encode_voice_wav(h, id.c_str(), wav.c_str(), out.c_str()) ? JNI_TRUE : JNI_FALSE;
#else
    (void)env;
    (void)handle;
    (void)voiceId;
    (void)wavPath;
    (void)outSafetensorsPath;
    return JNI_FALSE;
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeSpeakStream(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring text,
    jstring jaReading,
    jstring lang,
    jstring variety,
    jstring voiceId,
    jfloat temp,
    jint chunkFrames,
    jlong seed,
    jobject callback
) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    auto* h = reinterpret_cast<PokkaHandle*>(handle);
    if (!h || !callback) return -1;
    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onAudio = env->GetMethodID(cbClass, "onAudio", "([F)Z");
    if (!onAudio) return -2;

    CallbackContext ctx{env, callback, onAudio};
    std::string textStr = jstringToStdString(env, text);
    std::string jaStr = jstringToStdString(env, jaReading);
    std::string langStr = jstringToStdString(env, lang);
    std::string varStr = jstringToStdString(env, variety);
    std::string voiceStr = jstringToStdString(env, voiceId);

    bool ok = pokka_speak_stream(
        h,
        textStr.c_str(),
        jaStr.c_str(),
        langStr.c_str(),
        varStr.c_str(),
        voiceStr.c_str(),
        static_cast<float>(temp),
        static_cast<int>(chunkFrames),
        static_cast<uint64_t>(seed < 0 ? 0 : seed),
        pokkaAudioTrampoline,
        &ctx
    );
    return ok ? 0 : -4;
#else
    (void)env;
    (void)handle;
    (void)text;
    (void)jaReading;
    (void)lang;
    (void)variety;
    (void)voiceId;
    (void)temp;
    (void)chunkFrames;
    (void)seed;
    (void)callback;
    return -1;
#endif
}

JNIEXPORT void JNICALL
Java_com_wearai_localtts_server_engine_PokkaNativeBridge_nativeRelease(
    JNIEnv*,
    jobject,
    jlong handle
) {
#ifdef LOCAL_TTS_ENABLE_POKKA
    auto* h = reinterpret_cast<PokkaHandle*>(handle);
    if (h) pokka_free(h);
#else
    (void)handle;
#endif
}

} // extern "C"
