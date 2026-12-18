#include <jni.h>
#include <string>
#include <vector>

#ifdef LOCAL_TTS_ENABLE_PHONON
#include "ptts.h"
#endif

namespace {

struct CallbackContext {
    JNIEnv* env;
    jobject callbackObj;
    jmethodID onAudioMethod;
};

#ifdef LOCAL_TTS_ENABLE_PHONON
bool phononAudioTrampoline(const float* pcm, size_t n, void* userData) {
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

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_PhononNativeBridge_nativeIsPhononLinked(JNIEnv*, jobject) {
#ifdef LOCAL_TTS_ENABLE_PHONON
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jlong JNICALL
Java_com_wearai_localtts_server_engine_PhononNativeBridge_nativeInit(
    JNIEnv* env,
    jobject,
    jstring modelDir,
    jstring lang
) {
#ifdef LOCAL_TTS_ENABLE_PHONON
    std::string dir = jstringToStdString(env, modelDir);
    std::string langStr = jstringToStdString(env, lang);
    PttsHandle* h = ptts_new(dir.c_str(), PTTS_UNIT_CPU, langStr.c_str());
    return reinterpret_cast<jlong>(h);
#else
    (void)env;
    (void)modelDir;
    (void)lang;
    return 0L;
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_PhononNativeBridge_nativeSetLanguage(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring lang
) {
#ifdef LOCAL_TTS_ENABLE_PHONON
    auto* h = reinterpret_cast<PttsHandle*>(handle);
    if (!h) return JNI_FALSE;
    std::string langStr = jstringToStdString(env, lang);
    return ptts_set_language(h, langStr.c_str()) == 0 ? JNI_TRUE : JNI_FALSE;
#else
    (void)env;
    (void)handle;
    (void)lang;
    return JNI_FALSE;
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_PhononNativeBridge_nativeAddVoice(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring voiceName,
    jstring voicePath
) {
#ifdef LOCAL_TTS_ENABLE_PHONON
    auto* h = reinterpret_cast<PttsHandle*>(handle);
    if (!h) return JNI_FALSE;
    std::string name = jstringToStdString(env, voiceName);
    std::string path = jstringToStdString(env, voicePath);
    return ptts_add_voice(h, name.c_str(), path.c_str()) == 0 ? JNI_TRUE : JNI_FALSE;
#else
    (void)env;
    (void)handle;
    (void)voiceName;
    (void)voicePath;
    return JNI_FALSE;
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_PhononNativeBridge_nativeSpeak(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring text,
    jstring voiceName,
    jobject callback
) {
#ifdef LOCAL_TTS_ENABLE_PHONON
    auto* h = reinterpret_cast<PttsHandle*>(handle);
    if (!h || !callback) return -1;
    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onAudio = env->GetMethodID(cbClass, "onAudio", "([F)Z");
    if (!onAudio) return -2;

    CallbackContext ctx{env, callback, onAudio};
    std::string textStr = jstringToStdString(env, text);
    (void)voiceName;
    PttsResult result{};
    int rc = ptts_speak(h, textStr.c_str(), phononAudioTrampoline, &ctx, &result);
    return static_cast<jint>(rc);
#else
    (void)env;
    (void)handle;
    (void)text;
    (void)voiceName;
    (void)callback;
    return -1;
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_PhononNativeBridge_nativeSampleRate(
    JNIEnv*,
    jobject,
    jlong handle
) {
#ifdef LOCAL_TTS_ENABLE_PHONON
    auto* h = reinterpret_cast<PttsHandle*>(handle);
    return h ? static_cast<jint>(ptts_sample_rate(h)) : 24000;
#else
    (void)handle;
    return 24000;
#endif
}

JNIEXPORT void JNICALL
Java_com_wearai_localtts_server_engine_PhononNativeBridge_nativeRelease(
    JNIEnv*,
    jobject,
    jlong handle
) {
#ifdef LOCAL_TTS_ENABLE_PHONON
    auto* h = reinterpret_cast<PttsHandle*>(handle);
    if (h) ptts_free(h);
#else
    (void)handle;
#endif
}

} // extern "C"
