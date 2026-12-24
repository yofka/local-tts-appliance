#include <jni.h>

#include <android/log.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#ifdef LOCAL_TTS_ENABLE_LLAMACPP
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#endif

namespace {

constexpr const char* kLogTag = "LlamaCppTtsJni";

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

#ifdef LOCAL_TTS_ENABLE_LLAMACPP

std::mutex g_backendMu;
bool g_backendsInitialized = false;
std::string g_loadedDevicesSummary;
std::string g_globalLastError;

void setGlobalError(const std::string& msg) {
    std::lock_guard<std::mutex> lock(g_backendMu);
    g_globalLastError = msg;
}

void androidLlamaLogCallback(enum ggml_log_level level, const char* text, void*) {
    if (!text) return;
    int prio = ANDROID_LOG_DEBUG;
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: prio = ANDROID_LOG_ERROR; break;
        case GGML_LOG_LEVEL_WARN:  prio = ANDROID_LOG_WARN;  break;
        case GGML_LOG_LEVEL_INFO:  prio = ANDROID_LOG_INFO;  break;
        default:                   prio = ANDROID_LOG_DEBUG; break;
    }
    if (prio >= ANDROID_LOG_WARN) {
        __android_log_print(prio, kLogTag, "%s", text);
    }
}

std::string collectLoadedDevicesSummaryLocked() {
    std::ostringstream oss;
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        if (i > 0) oss << ", ";
        const char* name = ggml_backend_dev_name(dev);
        const char* desc = ggml_backend_dev_description(dev);
        oss << (name ? name : "unknown");
        if (desc && desc[0] != '\0' && (!name || std::strcmp(name, desc) != 0)) {
            oss << " (" << desc << ")";
        }
    }
    return oss.str();
}

ggml_backend_dev_t findOpenClGpuDevice() {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const enum ggml_backend_dev_type dtype = ggml_backend_dev_type(dev);
        if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return dev;
        }
    }
    return nullptr;
}

std::string ensureBackendsLoaded(const std::string& nativeLibDir) {
    std::lock_guard<std::mutex> lock(g_backendMu);
    if (!g_backendsInitialized) {
        llama_log_set(androidLlamaLogCallback, nullptr);
        mtmd_helper_log_set(androidLlamaLogCallback, nullptr);
        if (!nativeLibDir.empty()) {
            __android_log_print(ANDROID_LOG_INFO, kLogTag, "Loading ggml backends from: %s", nativeLibDir.c_str());
            ggml_backend_load_all_from_path(nativeLibDir.c_str());
        } else {
            ggml_backend_load_all();
        }
        llama_backend_init();
        g_backendsInitialized = true;
        g_loadedDevicesSummary = collectLoadedDevicesSummaryLocked();
        __android_log_print(ANDROID_LOG_INFO, kLogTag, "Loaded ggml devices: %s", g_loadedDevicesSummary.c_str());
    }
    return g_loadedDevicesSummary;
}

/**
 * Shared llama.cpp + libmtmd session handle.
 * Holds the backbone model, inference context, and multimodal projector/codec context
 * alongside the TTS generation helper so future ASR / Speech-to-Speech streams can
 * reuse the same loaded model & context without reloading weights.
 */
struct LlamaSessionHandle {
    llama_model* model = nullptr;
    llama_context* lctx = nullptr;
    mtmd_context* mctx = nullptr;
    mtmd_helper_gen_audio* audioGen = nullptr;
    int32_t sampleRate = 24000;
    int32_t nLayers = 0;
    int32_t nGpuLayers = 0;
    bool usingOpenCl = false;
    bool mmprojUseGpu = false;
    int32_t cpuThreads = 4;
    std::string activeBackend;
    std::string diagnostics;
    std::string lastError;
    std::mutex mu;

    void releaseAllLocked() {
        if (audioGen) {
            mtmd_helper_gen_audio_free(audioGen);
            audioGen = nullptr;
        }
        if (mctx) {
            mtmd_free(mctx);
            mctx = nullptr;
        }
        if (lctx) {
            llama_free(lctx);
            lctx = nullptr;
        }
        if (model) {
            llama_model_free(model);
            model = nullptr;
        }
    }
};

bool tryCreateSession(
    const std::string& modelPath,
    const std::string& mmprojPath,
    bool useOpenCl,
    int32_t requestedGpuLayers,
    bool mmprojUseGpu,
    int32_t cpuThreads,
    bool useMmap,
    int32_t nCtx,
    LlamaSessionHandle* outHandle,
    std::string& outErr
) {
    outHandle->releaseAllLocked();

    llama_model_params mparams = llama_model_default_params();
    mparams.load_mode = useMmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    mparams.n_gpu_layers = useOpenCl ? requestedGpuLayers : 0;

    llama_model* model = llama_model_load_from_file(modelPath.c_str(), mparams);
    if (!model) {
        outErr = "llama_model_load_from_file failed for " + modelPath;
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(std::max(1024, nCtx));
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_seq_max = 1;
    cparams.n_threads = std::max(1, cpuThreads);
    cparams.n_threads_batch = std::max(1, cpuThreads);
    cparams.embeddings = true;
    cparams.offload_kqv = useOpenCl;
    cparams.op_offload = useOpenCl;
    cparams.no_perf = true;

    llama_context* lctx = llama_init_from_model(model, cparams);
    if (!lctx) {
        llama_model_free(model);
        outErr = "llama_init_from_model failed";
        return false;
    }

    mtmd_context_params mtmdParams = mtmd_context_params_default();
    mtmdParams.use_gpu = useOpenCl && mmprojUseGpu;
    mtmdParams.n_threads = std::max(1, cpuThreads);
    mtmdParams.print_timings = false;

    mtmd_context* mctx = mtmd_init_from_file(mmprojPath.c_str(), model, mtmdParams);
    if (!mctx) {
        llama_free(lctx);
        llama_model_free(model);
        outErr = "mtmd_init_from_file failed for " + mmprojPath;
        return false;
    }

    const mtmd_gen_audio_info info = mtmd_gen_audio_get_info(mctx);
    if (info.type == MTMD_GEN_AUDIO_TYPE_NONE) {
        mtmd_free(mctx);
        llama_free(lctx);
        llama_model_free(model);
        outErr = "mmproj does not support audio generation (MTMD_GEN_AUDIO_TYPE_NONE)";
        return false;
    }

    mtmd_helper_gen_audio* audioGen = mtmd_helper_gen_audio_init(lctx, mctx);
    if (!audioGen) {
        mtmd_free(mctx);
        llama_free(lctx);
        llama_model_free(model);
        outErr = "mtmd_helper_gen_audio_init failed (check context size / model compatibility)";
        return false;
    }

    outHandle->model = model;
    outHandle->lctx = lctx;
    outHandle->mctx = mctx;
    outHandle->audioGen = audioGen;
    outHandle->sampleRate = info.sample_rate > 0 ? info.sample_rate : 24000;
    outHandle->nLayers = llama_model_n_layer(model);
    outHandle->nGpuLayers = useOpenCl ? requestedGpuLayers : 0;
    outHandle->usingOpenCl = useOpenCl;
    outHandle->mmprojUseGpu = useOpenCl && mmprojUseGpu;
    outHandle->cpuThreads = std::max(1, cpuThreads);
    return true;
}

bool emitFloatChunk(
    JNIEnv* env,
    jobject callbackObj,
    jmethodID onAudioMethod,
    const float* samples,
    size_t nSamples
) {
    if (!samples || nSamples == 0) return true;
    jfloatArray arr = env->NewFloatArray(static_cast<jsize>(nSamples));
    if (!arr) return false;
    env->SetFloatArrayRegion(arr, 0, static_cast<jsize>(nSamples), samples);
    const jboolean cont = env->CallBooleanMethod(callbackObj, onAudioMethod, arr);
    env->DeleteLocalRef(arr);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return false;
    }
    return cont == JNI_TRUE;
}

#endif

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_LlamaCppNativeBridge_nativeIsLinked(JNIEnv*, jobject) {
#ifdef LOCAL_TTS_ENABLE_LLAMACPP
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_LlamaCppNativeBridge_nativeLoadBackends(
    JNIEnv* env,
    jobject,
    jstring nativeLibDir
) {
#ifdef LOCAL_TTS_ENABLE_LLAMACPP
    const std::string dir = jstringToStdString(env, nativeLibDir);
    const std::string summary = ensureBackendsLoaded(dir);
    return env->NewStringUTF(summary.c_str());
#else
    (void)nativeLibDir;
    return env->NewStringUTF("unlinked");
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_LlamaCppNativeBridge_nativeHasOpenClBackend(
    JNIEnv*,
    jobject
) {
#ifdef LOCAL_TTS_ENABLE_LLAMACPP
    return findOpenClGpuDevice() != nullptr ? JNI_TRUE : JNI_FALSE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jlong JNICALL
Java_com_wearai_localtts_server_engine_LlamaCppNativeBridge_nativeInitSession(
    JNIEnv* env,
    jobject,
    jstring nativeLibDir,
    jstring modelPath,
    jstring mmprojPath,
    jboolean preferOpenCl,
    jint nGpuLayers,
    jboolean mmprojUseGpu,
    jint cpuThreads,
    jboolean useMmap,
    jint nCtx
) {
#ifdef LOCAL_TTS_ENABLE_LLAMACPP
    const std::string libDir = jstringToStdString(env, nativeLibDir);
    const std::string modelStr = jstringToStdString(env, modelPath);
    const std::string mmprojStr = jstringToStdString(env, mmprojPath);
    ensureBackendsLoaded(libDir);

    const int32_t threads = std::clamp(static_cast<int32_t>(cpuThreads), 1, 12);
    const int32_t ctxSize = std::clamp(static_cast<int32_t>(nCtx), 1024, 16384);
    const int32_t gpuLayers = static_cast<int32_t>(nGpuLayers);
    ggml_backend_dev_t gpuDev = findOpenClGpuDevice();
    const bool wantOpenCl = (preferOpenCl == JNI_TRUE) && (gpuDev != nullptr) && (gpuLayers != 0);

    auto* handle = new LlamaSessionHandle();
    std::string err;
    std::string fallbackReason;

    if (wantOpenCl) {
        if (tryCreateSession(
                modelStr,
                mmprojStr,
                /*useOpenCl=*/true,
                gpuLayers,
                mmprojUseGpu == JNI_TRUE,
                threads,
                useMmap == JNI_TRUE,
                ctxSize,
                handle,
                err)) {
            const char* devDesc = ggml_backend_dev_description(gpuDev);
            const char* devName = ggml_backend_dev_name(gpuDev);
            handle->activeBackend = std::string("OPENCL (") +
                (devDesc && devDesc[0] ? devDesc : (devName ? devName : "GPU")) + ")";
        } else {
            __android_log_print(ANDROID_LOG_WARN, kLogTag,
                "OpenCL session init failed (%s), falling back to CPU", err.c_str());
            fallbackReason = err;
            err.clear();
        }
    } else if (preferOpenCl == JNI_TRUE && gpuDev == nullptr) {
        fallbackReason = "OpenCL GPU device unavailable";
    }

    if (!handle->model) {
        if (!tryCreateSession(
                modelStr,
                mmprojStr,
                /*useOpenCl=*/false,
                0,
                false,
                threads,
                useMmap == JNI_TRUE,
                ctxSize,
                handle,
                err)) {
            setGlobalError(err);
            delete handle;
            return 0L;
        }
        handle->activeBackend = fallbackReason.empty()
            ? "CPU"
            : ("CPU (OpenCL fallback: " + fallbackReason + ")");
    }

    std::ostringstream diag;
    diag << "llama.cpp+mtmd | " << handle->activeBackend
         << " | " << threads << "T"
         << " | layers=" << handle->nLayers;
    if (handle->usingOpenCl) {
        diag << " (ngl=" << handle->nGpuLayers
             << ", mmproj=" << (handle->mmprojUseGpu ? "GPU" : "CPU") << ")";
    }
    diag << " | " << handle->sampleRate << "Hz | ctx=" << ctxSize;
    handle->diagnostics = diag.str();
    setGlobalError("");

    __android_log_print(ANDROID_LOG_INFO, kLogTag, "Session initialized: %s", handle->diagnostics.c_str());
    return reinterpret_cast<jlong>(handle);
#else
    (void)env;
    (void)nativeLibDir;
    (void)modelPath;
    (void)mmprojPath;
    (void)preferOpenCl;
    (void)nGpuLayers;
    (void)mmprojUseGpu;
    (void)cpuThreads;
    (void)useMmap;
    (void)nCtx;
    return 0L;
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_LlamaCppNativeBridge_nativeGetDiagnostics(
    JNIEnv* env,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_LLAMACPP
    auto* h = reinterpret_cast<LlamaSessionHandle*>(handlePtr);
    if (!h) return env->NewStringUTF("");
    std::lock_guard<std::mutex> lock(h->mu);
    return env->NewStringUTF(h->diagnostics.c_str());
#else
    (void)handlePtr;
    return env->NewStringUTF("LOCAL_TTS_ENABLE_LLAMACPP is OFF");
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_LlamaCppNativeBridge_nativeGetSampleRate(
    JNIEnv*,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_LLAMACPP
    auto* h = reinterpret_cast<LlamaSessionHandle*>(handlePtr);
    if (!h) return 24000;
    std::lock_guard<std::mutex> lock(h->mu);
    return h->sampleRate;
#else
    (void)handlePtr;
    return 24000;
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_LlamaCppNativeBridge_nativeLastError(
    JNIEnv* env,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_LLAMACPP
    if (handlePtr != 0L) {
        auto* h = reinterpret_cast<LlamaSessionHandle*>(handlePtr);
        std::lock_guard<std::mutex> lock(h->mu);
        if (!h->lastError.empty()) {
            return env->NewStringUTF(h->lastError.c_str());
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_backendMu);
        return env->NewStringUTF(g_globalLastError.c_str());
    }
#else
    (void)handlePtr;
    return env->NewStringUTF("LOCAL_TTS_ENABLE_LLAMACPP is OFF");
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_LlamaCppNativeBridge_nativeSynthesizeTtsStream(
    JNIEnv* env,
    jobject,
    jlong handlePtr,
    jbyteArray promptUtf8,
    jstring lang,
    jfloat temperature,
    jlong seed,
    jint maxFrames,
    jobject callback
) {
#ifdef LOCAL_TTS_ENABLE_LLAMACPP
    auto* h = reinterpret_cast<LlamaSessionHandle*>(handlePtr);
    if (!h || !h->lctx || !h->mctx || !h->audioGen || !callback) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(h->mu);
    h->lastError.clear();

    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onAudio = env->GetMethodID(cbClass, "onAudio", "([F)Z");
    if (!onAudio) {
        h->lastError = "FloatChunkCallback.onAudio([F)Z not found";
        return -2;
    }

    const std::string prompt = jbyteArrayToStdString(env, promptUtf8);
    const std::string langStr = jstringToStdString(env, lang);
    if (prompt.empty()) {
        h->lastError = "Empty TTS prompt";
        return -3;
    }

    const auto tStart = std::chrono::steady_clock::now();

    // Clear KV / conv caches cleanly before each utterance
    llama_memory_t mem = llama_get_memory(h->lctx);
    if (mem) {
        llama_memory_clear(mem, true);
    }
    mtmd_helper_gen_audio_reset(h->audioGen);

    mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
    inp.stream = true;
    inp.seq_id = 0;
    inp.prompt = prompt.c_str();
    inp.prompt_len = prompt.size();
    inp.lang = langStr.empty() ? nullptr : langStr.c_str();
    inp.temp = static_cast<float>(temperature);
    inp.seed = (seed > 0L) ? static_cast<uint32_t>(seed) : UINT32_MAX;
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;

    const int32_t setRc = mtmd_helper_gen_audio_set_input(h->audioGen, &inp);
    if (setRc != 0) {
        h->lastError = "mtmd_helper_gen_audio_set_input failed (rc=" + std::to_string(setRc) + ")";
        return -4;
    }

    const int32_t nBatch = static_cast<int32_t>(llama_n_batch(h->lctx));
    for (;;) {
        const int32_t rem = mtmd_helper_gen_audio_step_prompt(h->audioGen, nBatch);
        if (rem < 0) {
            h->lastError = "mtmd_helper_gen_audio_step_prompt failed";
            return -5;
        }
        if (rem == 0) {
            break;
        }
    }
    const auto tPromptDone = std::chrono::steady_clock::now();

    const float* hState = llama_get_embeddings_ith(h->lctx, -1);
    if (!hState) {
        h->lastError = "llama_get_embeddings_ith(-1) returned null";
        return -6;
    }

    const int32_t modelMax = mtmd_helper_gen_audio_max_frames(h->audioGen);
    int32_t frameLimit = 750; // 60 seconds @ 80 ms/frame safety ceiling
    if (maxFrames > 0) {
        frameLimit = static_cast<int32_t>(maxFrames);
    } else if (modelMax > 0) {
        frameLimit = modelMax;
    }

    bool stop = false;
    bool cancelled = false;
    bool gotFirstChunk = false;
    int32_t nFrames = 0;
    int64_t totalSamples = 0;
    double ttfaMs = -1.0;

    while (!stop && nFrames < frameLimit) {
        const float* hNext = nullptr;
        const int32_t stepRc = mtmd_helper_gen_audio_step_gen(
            h->audioGen,
            LLAMA_TOKEN_NULL,
            hState,
            &hNext,
            &stop
        );
        if (stepRc != 0) {
            h->lastError = "mtmd_helper_gen_audio_step_gen failed at frame " + std::to_string(nFrames);
            return -7;
        }

        int32_t sr = h->sampleRate;
        const char* data = nullptr;
        size_t dataLen = 0;
        int64_t nSamples = 0;
        if (mtmd_helper_gen_audio_get_output(h->audioGen, &sr, &data, &dataLen, &nSamples) == 0 &&
            nSamples > 0 && data != nullptr) {
            if (!gotFirstChunk) {
                gotFirstChunk = true;
                ttfaMs = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tStart
                ).count();
            }
            totalSamples += nSamples;
            if (!emitFloatChunk(
                    env,
                    callback,
                    onAudio,
                    reinterpret_cast<const float*>(data),
                    static_cast<size_t>(nSamples))) {
                cancelled = true;
                break;
            }
        }

        if (!hNext) {
            break;
        }
        hState = hNext;
        nFrames++;
    }

    if (!cancelled) {
        if (mtmd_helper_gen_audio_flush(h->audioGen) == 0) {
            int32_t sr = h->sampleRate;
            const char* data = nullptr;
            size_t dataLen = 0;
            int64_t nSamples = 0;
            if (mtmd_helper_gen_audio_get_output(h->audioGen, &sr, &data, &dataLen, &nSamples) == 0 &&
                nSamples > 0 && data != nullptr) {
                if (!gotFirstChunk) {
                    gotFirstChunk = true;
                    ttfaMs = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tStart
                    ).count();
                }
                totalSamples += nSamples;
                emitFloatChunk(
                    env,
                    callback,
                    onAudio,
                    reinterpret_cast<const float*>(data),
                    static_cast<size_t>(nSamples)
                );
            }
        }
    }

    const auto tEnd = std::chrono::steady_clock::now();
    const double promptMs = std::chrono::duration<double, std::milli>(tPromptDone - tStart).count();
    const double totalMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
    const double audioSec = h->sampleRate > 0 ? static_cast<double>(totalSamples) / h->sampleRate : 0.0;
    const double rtf = audioSec > 0.0 ? (totalMs / 1000.0) / audioSec : 0.0;
    __android_log_print(
        ANDROID_LOG_INFO,
        kLogTag,
        "TTS done (%s): frames=%d samples=%lld audio=%.2fs prompt=%.1fms ttfa=%.1fms total=%.1fms rtf=%.3f cancelled=%d",
        h->activeBackend.c_str(),
        nFrames,
        static_cast<long long>(totalSamples),
        audioSec,
        promptMs,
        ttfaMs,
        totalMs,
        rtf,
        cancelled ? 1 : 0
    );

    return cancelled ? 1 : 0;
#else
    (void)env;
    (void)handlePtr;
    (void)promptUtf8;
    (void)lang;
    (void)temperature;
    (void)seed;
    (void)maxFrames;
    (void)callback;
    return -1;
#endif
}

JNIEXPORT void JNICALL
Java_com_wearai_localtts_server_engine_LlamaCppNativeBridge_nativeReleaseSession(
    JNIEnv*,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_LLAMACPP
    auto* h = reinterpret_cast<LlamaSessionHandle*>(handlePtr);
    if (!h) return;
    {
        std::lock_guard<std::mutex> lock(h->mu);
        h->releaseAllLocked();
    }
    delete h;
#else
    (void)handlePtr;
#endif
}

} // extern "C"
