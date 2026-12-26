#include <jni.h>
#include <stddef.h>
#include <stdint.h>

extern void chibi_free_str(char *ptr);
extern void chibi_free_bytes(uint8_t *ptr, size_t len);
extern int64_t chibi_create(const char *tts_path, const char *yomi_path, const char *words_path, char **err_out);
extern char *chibi_get_meta_json(int64_t handle, char **err_out);
extern char *chibi_read_layer1_json(int64_t handle, const char *text, char **err_out);
extern uint8_t *chibi_synthesize_pcm16(
    int64_t handle,
    const int32_t *ids_ptr,
    size_t ids_len,
    const int32_t *stress_ptr,
    size_t stress_len,
    int32_t voice_index,
    float speed,
    size_t *out_len,
    char **err_out
);
extern void chibi_destroy(int64_t handle);

static void throw_runtime(JNIEnv *env, const char *msg) {
    jclass ex = (*env)->FindClass(env, "java/lang/RuntimeException");
    if (ex != NULL) {
        (*env)->ThrowNew(env, ex, msg != NULL ? msg : "Native Chibi error");
    }
}

JNIEXPORT jlong JNICALL
Java_com_wearai_localtts_chibi_ChibiNativeBridge_nativeCreate(
    JNIEnv *env,
    jclass clazz,
    jstring tts_path,
    jstring yomi_path,
    jstring words_path
) {
    (void)clazz;
    const char *c_tts = tts_path ? (*env)->GetStringUTFChars(env, tts_path, NULL) : "";
    const char *c_yomi = yomi_path ? (*env)->GetStringUTFChars(env, yomi_path, NULL) : "";
    const char *c_words = words_path ? (*env)->GetStringUTFChars(env, words_path, NULL) : "";
    char *err = NULL;

    int64_t handle = chibi_create(c_tts, c_yomi, c_words, &err);

    if (tts_path) (*env)->ReleaseStringUTFChars(env, tts_path, c_tts);
    if (yomi_path) (*env)->ReleaseStringUTFChars(env, yomi_path, c_yomi);
    if (words_path) (*env)->ReleaseStringUTFChars(env, words_path, c_words);

    if (err != NULL) {
        throw_runtime(env, err);
        chibi_free_str(err);
        return 0;
    }
    return (jlong)handle;
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_chibi_ChibiNativeBridge_nativeGetMetaJson(
    JNIEnv *env,
    jclass clazz,
    jlong handle
) {
    (void)clazz;
    char *err = NULL;
    char *json = chibi_get_meta_json((int64_t)handle, &err);
    if (err != NULL) {
        throw_runtime(env, err);
        chibi_free_str(err);
        if (json != NULL) chibi_free_str(json);
        return NULL;
    }
    jstring out = (*env)->NewStringUTF(env, json != NULL ? json : "{}");
    if (json != NULL) chibi_free_str(json);
    return out;
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_chibi_ChibiNativeBridge_nativeReadLayer1Json(
    JNIEnv *env,
    jclass clazz,
    jlong handle,
    jstring text
) {
    (void)clazz;
    const char *c_text = text ? (*env)->GetStringUTFChars(env, text, NULL) : "";
    char *err = NULL;
    char *json = chibi_read_layer1_json((int64_t)handle, c_text, &err);
    if (text) (*env)->ReleaseStringUTFChars(env, text, c_text);

    if (err != NULL) {
        throw_runtime(env, err);
        chibi_free_str(err);
        if (json != NULL) chibi_free_str(json);
        return NULL;
    }
    jstring out = (*env)->NewStringUTF(env, json != NULL ? json : "{}");
    if (json != NULL) chibi_free_str(json);
    return out;
}

JNIEXPORT jbyteArray JNICALL
Java_com_wearai_localtts_chibi_ChibiNativeBridge_nativeSynthesizePcm16(
    JNIEnv *env,
    jclass clazz,
    jlong handle,
    jintArray ids_arr,
    jintArray stress_arr,
    jint voice_index,
    jfloat speed
) {
    (void)clazz;
    jsize ids_len = ids_arr ? (*env)->GetArrayLength(env, ids_arr) : 0;
    jsize stress_len = stress_arr ? (*env)->GetArrayLength(env, stress_arr) : 0;
    jint *ids_elems = (ids_arr && ids_len > 0) ? (*env)->GetIntArrayElements(env, ids_arr, NULL) : NULL;
    jint *stress_elems = (stress_arr && stress_len > 0) ? (*env)->GetIntArrayElements(env, stress_arr, NULL) : NULL;

    size_t out_len = 0;
    char *err = NULL;
    uint8_t *pcm = chibi_synthesize_pcm16(
        (int64_t)handle,
        (const int32_t *)ids_elems,
        (size_t)ids_len,
        (const int32_t *)stress_elems,
        (size_t)stress_len,
        (int32_t)voice_index,
        (float)speed,
        &out_len,
        &err
    );

    if (ids_elems != NULL) (*env)->ReleaseIntArrayElements(env, ids_arr, ids_elems, JNI_ABORT);
    if (stress_elems != NULL) (*env)->ReleaseIntArrayElements(env, stress_arr, stress_elems, JNI_ABORT);

    if (err != NULL) {
        throw_runtime(env, err);
        chibi_free_str(err);
        if (pcm != NULL) chibi_free_bytes(pcm, out_len);
        return NULL;
    }

    jbyteArray result = (*env)->NewByteArray(env, (jsize)out_len);
    if (result != NULL && pcm != NULL && out_len > 0) {
        (*env)->SetByteArrayRegion(env, result, 0, (jsize)out_len, (const jbyte *)pcm);
    }
    if (pcm != NULL) chibi_free_bytes(pcm, out_len);
    return result;
}

JNIEXPORT void JNICALL
Java_com_wearai_localtts_chibi_ChibiNativeBridge_nativeDestroy(
    JNIEnv *env,
    jclass clazz,
    jlong handle
) {
    (void)env;
    (void)clazz;
    chibi_destroy((int64_t)handle);
}
