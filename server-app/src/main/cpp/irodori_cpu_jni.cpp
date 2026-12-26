#include <jni.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
#include "gguf.h"
#include "kernels.h"
#include "synthesizer.h"
#endif

namespace {

std::mutex gInitErrorMutex;
std::string gLastInitError;

void setGlobalInitError(const std::string& msg) {
    std::lock_guard<std::mutex> lock(gInitErrorMutex);
    gLastInitError = msg;
}

std::string getGlobalInitError() {
    std::lock_guard<std::mutex> lock(gInitErrorMutex);
    return gLastInitError;
}

std::string jstringToStdString(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    std::string out(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(s, chars);
    return out;
}

#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
struct IrodoriCpuHandle {
    irodori::Kernels kernels{};
    std::unique_ptr<irodori::Gguf> gguf;
    std::unique_ptr<irodori::Synthesizer> synth;
    irodori::Voice voice;
    bool hasVoice = false;
    bool hasFastDecoder = false;
    int configuredThreads = 4;
    std::string precisionName;
    std::string kernelName;
    std::string kernelWhy;
    std::string modelPath;
    std::string fastDecoderPath;
    std::atomic<bool> cancelled{false};
    std::mutex stateMutex;
    std::string lastError;
    std::string lastStageJson;
    std::string lastDiagnostics;
};

struct StreamCallbackCtx {
    JavaVM* jvm = nullptr;
    jobject globalCallback = nullptr;
    jmethodID onAudioMethod = nullptr;
    std::atomic<bool>* cancelFlag = nullptr;
};

bool dispatchFloatChunk(const StreamCallbackCtx& ctx, const float* samples, int64_t n) {
    if (!ctx.jvm || !ctx.globalCallback || !ctx.onAudioMethod || !samples || n <= 0) {
        return true;
    }
    if (ctx.cancelFlag && ctx.cancelFlag->load(std::memory_order_relaxed)) {
        return false;
    }

    JNIEnv* env = nullptr;
    bool attached = false;
    const jint envStatus = ctx.jvm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
    if (envStatus == JNI_EDETACHED) {
        if (ctx.jvm->AttachCurrentThread(&env, nullptr) != JNI_OK || !env) {
            return false;
        }
        attached = true;
    } else if (envStatus != JNI_OK || !env) {
        return false;
    }

    bool keepGoing = true;
    // Emit in manageable <= 16384-sample chunks (~680 ms @ 24 kHz) so JNI allocations stay bounded
    constexpr int64_t kMaxChunk = 16384;
    int64_t offset = 0;
    while (offset < n && keepGoing) {
        if (ctx.cancelFlag && ctx.cancelFlag->load(std::memory_order_relaxed)) {
            keepGoing = false;
            break;
        }
        const jsize chunkLen = static_cast<jsize>(std::min(kMaxChunk, n - offset));
        jfloatArray arr = env->NewFloatArray(chunkLen);
        if (!arr) {
            keepGoing = false;
            break;
        }
        env->SetFloatArrayRegion(arr, 0, chunkLen, samples + offset);
        const jboolean cont = env->CallBooleanMethod(ctx.globalCallback, ctx.onAudioMethod, arr);
        env->DeleteLocalRef(arr);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            keepGoing = false;
            break;
        }
        if (cont != JNI_TRUE) {
            keepGoing = false;
            if (ctx.cancelFlag) {
                ctx.cancelFlag->store(true, std::memory_order_relaxed);
            }
            break;
        }
        offset += chunkLen;
    }

    if (attached) {
        ctx.jvm->DetachCurrentThread();
    }
    return keepGoing;
}

std::string buildDiagnosticsSummary(const IrodoriCpuHandle& h) {
    std::ostringstream oss;
    oss << "irodori-cpu"
        << " | kernel=" << h.kernelName
        << " | prec=" << h.precisionName
        << " | threads=" << h.configuredThreads
        << " | fast24k=" << (h.hasFastDecoder ? "yes" : "no")
        << " | steps=" << h.synth->default_steps()
        << (h.synth->fixed_steps() ? "(PDD-fixed)" : "(MF/RF)")
        << " | caption=" << (h.synth->has_caption() ? "yes" : "no")
        << " | style=" << (h.synth->has_style() ? "yes" : "no")
        << " | tags=" << (h.synth->has_tags() ? "yes" : "no")
        << " | voice=" << (h.hasVoice ? "gguf" : "none/caption");
    if (!h.kernelWhy.empty()) {
        oss << " | note=" << h.kernelWhy;
    }
    return oss.str();
}
#endif

}  // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeIsLinked(JNIEnv*, jobject) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jlong JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeInit(
    JNIEnv* env,
    jobject,
    jstring modelPath,
    jstring fastDecoderPath,
    jint threads,
    jstring precision,
    jboolean lowMemory
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    try {
        setGlobalInitError("");
        const std::string modelStr = jstringToStdString(env, modelPath);
        const std::string fastStr = jstringToStdString(env, fastDecoderPath);
        const std::string precStr = jstringToStdString(env, precision);
        const int numThreads = threads > 0 ? static_cast<int>(threads) : 4;

        irodori::set_threads(numThreads);
        const irodori::Precisions prec = irodori::parse_precisions(precStr.empty() ? "int8" : precStr);
        const char* why = nullptr;
        const irodori::Kernels kernels = irodori::select_kernels(prec, &why);

        auto handle = std::make_unique<IrodoriCpuHandle>();
        handle->kernels = kernels;
        handle->configuredThreads = numThreads;
        handle->precisionName = irodori::precisions_name(prec);
        handle->kernelName = kernels.name ? kernels.name : "unknown";
        handle->kernelWhy = why ? why : "";
        handle->modelPath = modelStr;
        handle->fastDecoderPath = fastStr;

        handle->gguf = std::make_unique<irodori::Gguf>(modelStr);
        handle->synth = std::make_unique<irodori::Synthesizer>(
            *handle->gguf,
            handle->kernels,
            prec,
            lowMemory == JNI_TRUE,
            fastStr
        );

        const auto& decs = handle->synth->decoders();
        handle->hasFastDecoder = false;
        for (const auto& d : decs) {
            if (d == irodori::kFastDecoder) {
                handle->hasFastDecoder = true;
                break;
            }
        }
        handle->lastDiagnostics = buildDiagnosticsSummary(*handle);
        return reinterpret_cast<jlong>(handle.release());
    } catch (const std::exception& e) {
        setGlobalInitError(e.what());
        return 0L;
    } catch (...) {
        setGlobalInitError("Unknown C++ exception during irodori-cpu initialization");
        return 0L;
    }
#else
    (void)env;
    (void)modelPath;
    (void)fastDecoderPath;
    (void)threads;
    (void)precision;
    (void)lowMemory;
    setGlobalInitError("LOCAL_TTS_ENABLE_IRODORI_CPU is OFF");
    return 0L;
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeLoadVoice(
    JNIEnv* env,
    jobject,
    jlong handlePtr,
    jstring voiceGgufPath
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    if (!h || !h->synth) return JNI_FALSE;
    try {
        const std::string path = jstringToStdString(env, voiceGgufPath);
        irodori::Voice v = h->synth->load_voice(path);
        std::lock_guard<std::mutex> lock(h->stateMutex);
        h->voice = std::move(v);
        h->hasVoice = h->voice.tokens > 0;
        h->lastDiagnostics = buildDiagnosticsSummary(*h);
        h->lastError.clear();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(h->stateMutex);
        h->lastError = e.what();
        return JNI_FALSE;
    }
#else
    (void)env;
    (void)handlePtr;
    (void)voiceGgufPath;
    return JNI_FALSE;
#endif
}

JNIEXPORT void JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeClearVoice(
    JNIEnv*,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    if (!h) return;
    std::lock_guard<std::mutex> lock(h->stateMutex);
    h->voice = irodori::Voice{};
    h->hasVoice = false;
    if (h->synth) {
        h->lastDiagnostics = buildDiagnosticsSummary(*h);
    }
#else
    (void)handlePtr;
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeSupportsFastDecoder(
    JNIEnv*,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    return (h && h->hasFastDecoder) ? JNI_TRUE : JNI_FALSE;
#else
    (void)handlePtr;
    return JNI_FALSE;
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeDefaultSteps(
    JNIEnv*,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    return (h && h->synth) ? static_cast<jint>(h->synth->default_steps()) : 2;
#else
    (void)handlePtr;
    return 2;
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeFixedSteps(
    JNIEnv*,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    return (h && h->synth && h->synth->fixed_steps()) ? JNI_TRUE : JNI_FALSE;
#else
    (void)handlePtr;
    return JNI_FALSE;
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeSampleRate(
    JNIEnv*,
    jobject,
    jlong handlePtr,
    jboolean useFastDecoder
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    if (!h || !h->synth) return 24000;
    if (useFastDecoder == JNI_TRUE && h->hasFastDecoder) {
        return 24000;
    }
    return static_cast<jint>(h->synth->sample_rate());
#else
    (void)handlePtr;
    (void)useFastDecoder;
    return 24000;
#endif
}

JNIEXPORT jint JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeSynthesize(
    JNIEnv* env,
    jobject,
    jlong handlePtr,
    jstring text,
    jstring voiceCaption,
    jstring styleInstruct,
    jboolean useFastDecoder,
    jlong seed,
    jint steps,
    jobject callback
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    if (!h || !h->synth || !callback) return -1;

    JavaVM* jvm = nullptr;
    if (env->GetJavaVM(&jvm) != JNI_OK || !jvm) return -2;

    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onAudio = env->GetMethodID(cbClass, "onAudio", "([F)Z");
    env->DeleteLocalRef(cbClass);
    if (!onAudio) return -3;

    jobject globalCb = env->NewGlobalRef(callback);
    if (!globalCb) return -4;

    struct GlobalRefGuard {
        JNIEnv* env;
        jobject ref;
        ~GlobalRefGuard() {
            if (env && ref) env->DeleteGlobalRef(ref);
        }
    } guard{env, globalCb};

    h->cancelled.store(false, std::memory_order_relaxed);

    try {
        irodori::Request req;
        req.text = jstringToStdString(env, text);
        const std::string captionStr = jstringToStdString(env, voiceCaption);
        const std::string styleStr = jstringToStdString(env, styleInstruct);

        irodori::Voice activeVoice;
        {
            std::lock_guard<std::mutex> lock(h->stateMutex);
            // If a voice caption is explicitly provided, irodori-cpu requires an empty reference voice
            if (captionStr.empty() && h->hasVoice) {
                activeVoice = h->voice;
            }
        }
        if (!captionStr.empty() && h->synth->has_caption()) {
            req.caption = captionStr;
        }
        if (!styleStr.empty() && h->synth->has_style()) {
            req.style = styleStr;
        }

        req.seed = static_cast<uint64_t>(seed);
        if (h->synth->fixed_steps()) {
            req.steps = 0;  // use PDD model's fixed default steps
        } else if (steps > 0) {
            req.steps = static_cast<int>(steps);
        } else {
            req.steps = 0;
        }

        const bool wantFast = (useFastDecoder == JNI_TRUE) && h->hasFastDecoder;
        req.decoder = wantFast ? irodori::kFastDecoder : irodori::kOwnDecoder;
        req.native_rate = wantFast;
        req.cancelled = [h]() {
            return h->cancelled.load(std::memory_order_relaxed);
        };

        StreamCallbackCtx cbCtx{jvm, globalCb, onAudio, &h->cancelled};
        const auto tStart = std::chrono::steady_clock::now();
        const irodori::Synthesizer::Result res = h->synth->synthesize(
            req,
            activeVoice,
            [&cbCtx](const float* samples, int64_t n) {
                dispatchFloatChunk(cbCtx, samples, n);
            }
        );
        const double wallMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tStart
        ).count();

        const int outRate = h->synth->output_rate(req);
        const int64_t audioMs = outRate > 0
            ? static_cast<int64_t>((res.samples.size() * 1000ULL) / static_cast<size_t>(outRate))
            : 0;
        const int effSteps = req.steps > 0 ? req.steps : h->synth->default_steps();

        std::ostringstream stageJson;
        stageJson << "{"
                  << "\"frames\":" << res.frames << ","
                  << "\"tokens\":" << res.tokens << ","
                  << "\"steps\":" << effSteps << ","
                  << "\"sampleRate\":" << outRate << ","
                  << "\"audioMs\":" << audioMs << ","
                  << "\"textMs\":" << static_cast<int64_t>(res.stages.seconds[static_cast<int>(irodori::Stage::Text)] * 1000.0) << ","
                  << "\"durMs\":" << static_cast<int64_t>(res.stages.seconds[static_cast<int>(irodori::Stage::Duration)] * 1000.0) << ","
                  << "\"prepareMs\":" << static_cast<int64_t>(res.stages.seconds[static_cast<int>(irodori::Stage::Prepare)] * 1000.0) << ","
                  << "\"ditMs\":" << static_cast<int64_t>(res.stages.seconds[static_cast<int>(irodori::Stage::Sampling)] * 1000.0) << ","
                  << "\"codecMs\":" << static_cast<int64_t>(res.stages.seconds[static_cast<int>(irodori::Stage::Codec)] * 1000.0) << ","
                  << "\"totalMs\":" << static_cast<int64_t>(wallMs) << ","
                  << "\"decoder\":\"" << req.decoder << "\""
                  << "}";

        {
            std::lock_guard<std::mutex> lock(h->stateMutex);
            h->lastStageJson = stageJson.str();
            h->lastError.clear();
        }
        return h->cancelled.load(std::memory_order_relaxed) ? 1 : 0;
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(h->stateMutex);
        h->lastError = e.what();
        return -5;
    } catch (...) {
        std::lock_guard<std::mutex> lock(h->stateMutex);
        h->lastError = "Unknown C++ exception during irodori-cpu synthesize";
        return -6;
    }
#else
    (void)env;
    (void)handlePtr;
    (void)text;
    (void)voiceCaption;
    (void)styleInstruct;
    (void)useFastDecoder;
    (void)seed;
    (void)steps;
    (void)callback;
    return -1;
#endif
}

JNIEXPORT void JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeCancel(
    JNIEnv*,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    if (h) {
        h->cancelled.store(true, std::memory_order_relaxed);
    }
#else
    (void)handlePtr;
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeLastDiagnostics(
    JNIEnv* env,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    if (!h) return env->NewStringUTF("");
    std::lock_guard<std::mutex> lock(h->stateMutex);
    return env->NewStringUTF(h->lastDiagnostics.c_str());
#else
    (void)handlePtr;
    return env->NewStringUTF("LOCAL_TTS_ENABLE_IRODORI_CPU=OFF");
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeLastStageJson(
    JNIEnv* env,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    if (!h) return env->NewStringUTF("");
    std::lock_guard<std::mutex> lock(h->stateMutex);
    return env->NewStringUTF(h->lastStageJson.c_str());
#else
    (void)handlePtr;
    return env->NewStringUTF("");
#endif
}

JNIEXPORT jstring JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeLastError(
    JNIEnv* env,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    if (!h) {
        const std::string err = getGlobalInitError();
        return env->NewStringUTF(err.c_str());
    }
    std::lock_guard<std::mutex> lock(h->stateMutex);
    return env->NewStringUTF(h->lastError.c_str());
#else
    (void)handlePtr;
    const std::string err = getGlobalInitError();
    return env->NewStringUTF(err.empty() ? "LOCAL_TTS_ENABLE_IRODORI_CPU is OFF" : err.c_str());
#endif
}

JNIEXPORT void JNICALL
Java_com_wearai_localtts_server_engine_IrodoriCpuNativeBridge_nativeRelease(
    JNIEnv*,
    jobject,
    jlong handlePtr
) {
#ifdef LOCAL_TTS_ENABLE_IRODORI_CPU
    auto* h = reinterpret_cast<IrodoriCpuHandle*>(handlePtr);
    delete h;
#else
    (void)handlePtr;
#endif
}

}  // extern "C"
