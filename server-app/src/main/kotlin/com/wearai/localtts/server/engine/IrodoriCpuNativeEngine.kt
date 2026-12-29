package com.wearai.localtts.server.engine

import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Low-level JNI bridge to `liblocaltts_irodori_jni.so` (wrapping `nyosegawa/irodori-cpu`
 * pure C++17 GGUF runtime with ARM64 NEON / dotprod / i8mm / bf16 kernels and `fast-24k.gguf`).
 */
internal object IrodoriCpuNativeBridge {
    @Volatile
    var isNativeLoaded: Boolean = false
        private set

    init {
        isNativeLoaded = try {
            System.loadLibrary("localtts_irodori_jni")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    fun interface FloatChunkCallback {
        /**
         * Invoked from native worker thread as audio is decoded.
         * Returning `false` immediately requests synthesis cancellation (barge-in).
         */
        fun onAudio(samples: FloatArray): Boolean
    }

    external fun nativeIsLinked(): Boolean
    external fun nativeInit(
        modelPath: String,
        fastDecoderPath: String,
        threads: Int,
        precision: String,
        lowMemory: Boolean,
    ): Long

    external fun nativeLoadVoice(handle: Long, voiceGgufPath: String): Boolean
    external fun nativeClearVoice(handle: Long)
    external fun nativeSupportsFastDecoder(handle: Long): Boolean
    external fun nativeDefaultSteps(handle: Long): Int
    external fun nativeFixedSteps(handle: Long): Boolean
    external fun nativeSampleRate(handle: Long, useFastDecoder: Boolean): Int
    external fun nativeSynthesize(
        handle: Long,
        text: String,
        voiceCaption: String,
        styleInstruct: String,
        useFastDecoder: Boolean,
        seed: Long,
        steps: Int,
        callback: FloatChunkCallback,
    ): Int

    external fun nativeCancel(handle: Long)
    external fun nativeLastDiagnostics(handle: Long): String
    external fun nativeLastStageJson(handle: Long): String
    external fun nativeLastError(handle: Long): String
    external fun nativeRelease(handle: Long)
}

@Serializable
data class IrodoriCpuStageStats(
    val frames: Int = 0,
    val tokens: Int = 0,
    val steps: Int = 2,
    val sampleRate: Int = 24_000,
    val audioMs: Long = 0L,
    val textMs: Long = 0L,
    val durMs: Long = 0L,
    val prepareMs: Long = 0L,
    val ditMs: Long = 0L,
    val codecMs: Long = 0L,
    val totalMs: Long = 0L,
    val decoder: String = "fast-24k",
)

data class ResolvedIrodoriCpuFiles(
    val mainModel: File,
    val fastDecoder: File?,
    val voiceFiles: List<File>,
)

/**
 * Abstraction over `liblocaltts_irodori_jni.so` so [IrodoriCpuNativeEngine] can be
 * thoroughly unit-tested on JVM without Android native libraries.
 */
interface IrodoriCpuRuntimeBackend {
    val diagnostics: String
    val supportsFastDecoder: Boolean
    val defaultSteps: Int
    val fixedSteps: Boolean

    fun sampleRate(useFastDecoder: Boolean): Int

    fun load(
        modelFile: File,
        fastDecoderFile: File?,
        cpuThreads: Int,
        precision: String,
        lowMemory: Boolean,
    )

    fun loadVoice(voiceGgufFile: File): Boolean
    fun clearVoice()

    fun synthesize(
        text: String,
        voiceCaption: String,
        styleInstruct: String,
        useFastDecoder: Boolean,
        seed: Long,
        steps: Int,
        onFloatChunk: (FloatArray) -> Boolean,
    ): IrodoriCpuStageStats?

    fun cancel()
    fun close()
}

class NativeIrodoriCpuRuntimeBackend : IrodoriCpuRuntimeBackend {
    private val json = Json { ignoreUnknownKeys = true }

    @Volatile
    private var nativeHandle: Long = 0L

    @Volatile
    private var _diagnostics: String = "Uninitialized"
    override val diagnostics: String get() = _diagnostics

    override val supportsFastDecoder: Boolean
        get() {
            val h = nativeHandle
            return h != 0L && IrodoriCpuNativeBridge.isNativeLoaded &&
                IrodoriCpuNativeBridge.nativeSupportsFastDecoder(h)
        }

    override val defaultSteps: Int
        get() {
            val h = nativeHandle
            return if (h != 0L && IrodoriCpuNativeBridge.isNativeLoaded) {
                IrodoriCpuNativeBridge.nativeDefaultSteps(h)
            } else {
                2
            }
        }

    override val fixedSteps: Boolean
        get() {
            val h = nativeHandle
            return h != 0L && IrodoriCpuNativeBridge.isNativeLoaded &&
                IrodoriCpuNativeBridge.nativeFixedSteps(h)
        }

    override fun sampleRate(useFastDecoder: Boolean): Int {
        val h = nativeHandle
        if (h == 0L || !IrodoriCpuNativeBridge.isNativeLoaded) {
            return if (useFastDecoder) 24_000 else 48_000
        }
        return IrodoriCpuNativeBridge.nativeSampleRate(h, useFastDecoder)
    }

    override fun load(
        modelFile: File,
        fastDecoderFile: File?,
        cpuThreads: Int,
        precision: String,
        lowMemory: Boolean,
    ) {
        close()
        require(IrodoriCpuNativeBridge.isNativeLoaded) {
            "Native library liblocaltts_irodori_jni.so is not packaged. Run server-app/scripts/build_irodori_cpu_android.ps1 (or .sh)."
        }
        require(IrodoriCpuNativeBridge.nativeIsLinked()) {
            "JNI bridge built without irodori-cpu (LOCAL_TTS_ENABLE_IRODORI_CPU=OFF). Run server-app/scripts/build_irodori_cpu_android.ps1 (or .sh)."
        }

        val handle = IrodoriCpuNativeBridge.nativeInit(
            modelPath = modelFile.absolutePath,
            fastDecoderPath = fastDecoderFile?.absolutePath.orEmpty(),
            threads = cpuThreads.coerceIn(1, 12),
            precision = precision.ifBlank { "int8" },
            lowMemory = lowMemory,
        )
        if (handle == 0L) {
            val err = runCatching { IrodoriCpuNativeBridge.nativeLastError(0L) }.getOrDefault("")
            val suffix = if (err.isNotBlank()) ": $err" else ""
            throw IllegalStateException("Failed to initialize irodori-cpu from ${modelFile.name}$suffix")
        }
        nativeHandle = handle
        _diagnostics = runCatching { IrodoriCpuNativeBridge.nativeLastDiagnostics(handle) }
            .getOrDefault("irodori-cpu ready")
    }

    override fun loadVoice(voiceGgufFile: File): Boolean {
        val h = nativeHandle
        if (h == 0L || !voiceGgufFile.isFile) return false
        val ok = IrodoriCpuNativeBridge.nativeLoadVoice(h, voiceGgufFile.absolutePath)
        _diagnostics = runCatching { IrodoriCpuNativeBridge.nativeLastDiagnostics(h) }.getOrDefault(_diagnostics)
        return ok
    }

    override fun clearVoice() {
        val h = nativeHandle
        if (h != 0L && IrodoriCpuNativeBridge.isNativeLoaded) {
            IrodoriCpuNativeBridge.nativeClearVoice(h)
            _diagnostics = runCatching { IrodoriCpuNativeBridge.nativeLastDiagnostics(h) }.getOrDefault(_diagnostics)
        }
    }

    override fun synthesize(
        text: String,
        voiceCaption: String,
        styleInstruct: String,
        useFastDecoder: Boolean,
        seed: Long,
        steps: Int,
        onFloatChunk: (FloatArray) -> Boolean,
    ): IrodoriCpuStageStats? {
        val h = nativeHandle
        check(h != 0L) { "IrodoriCpuRuntimeBackend is not loaded" }
        val rc = IrodoriCpuNativeBridge.nativeSynthesize(
            handle = h,
            text = text,
            voiceCaption = voiceCaption,
            styleInstruct = styleInstruct,
            useFastDecoder = useFastDecoder,
            seed = seed,
            steps = steps,
            callback = { samples -> onFloatChunk(samples) },
        )
        if (rc < 0) {
            val err = runCatching { IrodoriCpuNativeBridge.nativeLastError(h) }.getOrDefault("")
            val suffix = if (err.isNotBlank()) ": $err" else ""
            throw IllegalStateException("irodori-cpu synthesize failed (rc=$rc)$suffix")
        }
        val rawJson = runCatching { IrodoriCpuNativeBridge.nativeLastStageJson(h) }.getOrDefault("")
        return if (rawJson.isNotBlank()) {
            runCatching { json.decodeFromString<IrodoriCpuStageStats>(rawJson) }.getOrNull()
        } else {
            null
        }
    }

    override fun cancel() {
        val h = nativeHandle
        if (h != 0L && IrodoriCpuNativeBridge.isNativeLoaded) {
            IrodoriCpuNativeBridge.nativeCancel(h)
        }
    }

    override fun close() {
        val h = nativeHandle
        nativeHandle = 0L
        if (h != 0L && IrodoriCpuNativeBridge.isNativeLoaded) {
            IrodoriCpuNativeBridge.nativeRelease(h)
        }
        _diagnostics = "Closed"
    }
}

/**
 * Pure C++17 NDK engine powered by `nyosegawa/irodori-cpu` (`libirodori.a`) running
 * `Irodori-TTS-v5-Small-PDD-2step` (or MF / RF) Q8_0 GGUF + Aratako `fast-24k.gguf` decoder
 * on ARM64 NEON / dotprod / i8mm / bf16 kernels.
 *
 * Advantages over ORT ONNX v4.1:
 *  - Native 2-step PDD distillation (DeNA) with v5 natural prosody, emotion tags (`[laugh]`, `[sigh]`, ...),
 *    and separate Voice Design (`voice_caption`) + Style Instruction (`style`).
 *  - Direct ARM64 `i8mm` / `dotprod` / `bf16` matmul kernels without ORT graph overhead.
 *  - Supports `.voice.gguf` speaker profiles as well as zero-reference Voice Design captions.
 */
class IrodoriCpuNativeEngine(
    private val backend: IrodoriCpuRuntimeBackend = NativeIrodoriCpuRuntimeBackend(),
) : TtsEngine {

    override val id: String = ENGINE_ID

    @Volatile
    private var initialized: Boolean = false

    @Volatile
    private var runtimeConfig: EngineRuntimeConfig = EngineRuntimeConfig()

    @Volatile
    private var resolvedFiles: ResolvedIrodoriCpuFiles? = null

    @Volatile
    private var activeVoiceId: String = EngineVoiceCatalog.IRODORI_AUTO_VOICE_ID

    @Volatile
    private var activeVoiceCaption: String? = null

    @Volatile
    private var activeStyleInstruct: String? = null

    @Volatile
    private var activeVoiceGgufName: String? = null

    @Volatile
    var lastStageProfile: IrodoriStageProfile? = null
        private set

    private val useFastDecoder: Boolean
        get() = runtimeConfig.preferDistilledDecoder && backend.supportsFastDecoder

    val runtimeDiagnostics: String
        get() {
            val modelName = resolvedFiles?.mainModel?.name ?: "unloaded"
            val decTag = if (useFastDecoder) "fast-24k" else "codec-48k"
            val voiceTag = activeVoiceGgufName ?: activeVoiceId
            val stageTag = lastStageProfile?.let { p ->
                " | last(txt=${p.textMs}ms,dur=${p.durMs}ms,prep=${p.ctxMs}ms,dit=${p.ditTotalMs}ms,dec=${p.decTotalMs}ms,tot=${p.totalPipelineMs}ms,aud=${p.audioMs}ms)"
            }.orEmpty()
            return "${backend.diagnostics} | model=$modelName | dec=$decTag | voice=$voiceTag$stageTag"
        }

    fun availableVoiceGgufFiles(): List<File> = resolvedFiles?.voiceFiles.orEmpty()

    fun setActiveVoiceAndStyle(voiceId: String?, captionOrStyle: String? = null, styleInstruct: String? = null) {
        val cleanedId = voiceId?.trim().orEmpty().ifEmpty { EngineVoiceCatalog.IRODORI_AUTO_VOICE_ID }
        activeVoiceId = cleanedId

        // Check if voiceId matches a local .voice.gguf file
        val matchingVoiceFile = resolvedFiles?.voiceFiles?.firstOrNull { f ->
            val stem = voiceStem(f)
            stem.equals(cleanedId, ignoreCase = true) || f.name.equals(cleanedId, ignoreCase = true)
        }
        if (matchingVoiceFile != null && initialized) {
            if (backend.loadVoice(matchingVoiceFile)) {
                activeVoiceGgufName = matchingVoiceFile.name
                activeVoiceCaption = null
                activeStyleInstruct = styleInstruct?.trim()?.ifEmpty { null }
                    ?: captionOrStyle?.trim()?.ifEmpty { null }
                return
            }
        }

        if (initialized) {
            backend.clearVoice()
        }
        activeVoiceGgufName = null
        val resolvedCaption = captionOrStyle?.trim()?.ifEmpty { null }
            ?: EngineVoiceCatalog.resolveIrodoriCaption(cleanedId, "")
        activeVoiceCaption = resolvedCaption
        activeStyleInstruct = styleInstruct?.trim()?.ifEmpty { null }
    }

    override val capabilities: EngineCapabilities
        get() = EngineCapabilities(
            supportedLanguages = setOf("auto", "ja", "japanese", "en"),
            nativeSampleRate = if (initialized) backend.sampleRate(useFastDecoder) else 24_000,
            supportsStyleInstruct = true,
            supportsStreaming = true,
            requiresReferenceAudio = false,
        )

    override val isReady: Boolean
        get() = initialized

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) = withContext(Dispatchers.IO) {
        val dir = requireNotNull(modelDir) {
            "modelDir is required for $ENGINE_ID. Place Irodori-TTS v5 GGUF (+ optional fast-24k.gguf) in models/$ENGINE_ID/."
        }
        require(dir.isDirectory) { "Irodori C++ model directory does not exist: ${dir.absolutePath}" }

        val files = resolveModelFiles(dir)
        runtimeConfig = config
        resolvedFiles = files

        val precision = config.irodoriCpuPrecision.trim().ifEmpty { DEFAULT_PRECISION }
        backend.load(
            modelFile = files.mainModel,
            fastDecoderFile = files.fastDecoder,
            cpuThreads = config.cpuThreads.coerceIn(1, 12),
            precision = precision,
            lowMemory = config.irodoriCpuLowMemory,
        )
        initialized = true
        lastStageProfile = null

        if (config.defaultVoiceId.isNotBlank() || config.defaultStyleInstruct.isNotBlank()) {
            setActiveVoiceAndStyle(
                voiceId = config.defaultVoiceId,
                captionOrStyle = config.defaultStyleInstruct,
            )
        }
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) = withContext(Dispatchers.IO) {
        check(initialized) { "$ENGINE_ID must be initialized before loading a voice profile" }
        val ggufVoice = profile.cachedEmbeddingPath?.takeIf { it.isFile && it.name.endsWith(".gguf", ignoreCase = true) }
            ?: profile.referenceWavPath?.takeIf { it.isFile && it.name.endsWith(".gguf", ignoreCase = true) }
        if (ggufVoice != null && backend.loadVoice(ggufVoice)) {
            activeVoiceId = profile.id
            activeVoiceGgufName = ggufVoice.name
            activeVoiceCaption = null
        } else {
            setActiveVoiceAndStyle(profile.id, null)
        }
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = callbackFlow {
        check(initialized) { "$ENGINE_ID is not initialized" }
        if (cancelFlag.get()) {
            close()
            return@callbackFlow
        }

        val effectiveFast = useFastDecoder
        val sampleRate = backend.sampleRate(effectiveFast)
        val reqVoiceId = request.voiceId.trim()
        val (captionToUse, styleToUse) = resolveCaptionAndStyle(request)

        // If request explicitly names a different .voice.gguf, load it; if caption is given, native code ignores reference voice
        if (reqVoiceId.isNotEmpty() &&
            !reqVoiceId.equals(VoiceProfileStore.DEFAULT_MOCK_VOICE_ID, ignoreCase = true) &&
            !reqVoiceId.equals(activeVoiceId, ignoreCase = true)
        ) {
            val matchingVoice = resolvedFiles?.voiceFiles?.firstOrNull { f ->
                voiceStem(f).equals(reqVoiceId, ignoreCase = true) || f.name.equals(reqVoiceId, ignoreCase = true)
            }
            if (matchingVoice != null) {
                backend.loadVoice(matchingVoice)
                activeVoiceGgufName = matchingVoice.name
                activeVoiceId = reqVoiceId
            }
        }

        val steps = if (backend.fixedSteps) 0 else runtimeConfig.irodoriSteps.coerceIn(0, 40)
        val seed = DEFAULT_SESSION_SEED
        var seqNo = 0
        var anyNonSilent = false
        var totalSamples = 0L
        val wallStartNs = System.nanoTime()
        var firstChunkNs = 0L
        var completedNormally = false

        withContext(Dispatchers.Default) {
            try {
                val stats = backend.synthesize(
                    text = request.text,
                    voiceCaption = captionToUse,
                    styleInstruct = styleToUse,
                    useFastDecoder = effectiveFast,
                    seed = seed,
                    steps = steps,
                ) { floatChunk ->
                    if (cancelFlag.get()) {
                        backend.cancel()
                        return@synthesize false
                    }
                    if (floatChunk.isEmpty()) return@synthesize true
                    if (firstChunkNs == 0L) {
                        firstChunkNs = System.nanoTime()
                    }
                    totalSamples += floatChunk.size
                    if (!anyNonSilent && computeRms(floatChunk) >= DIGITAL_SILENCE_RMS_THRESHOLD) {
                        anyNonSilent = true
                    }
                    val pcmBytes = floatToPcm16Le(floatChunk)
                    val sent = trySend(
                        PcmAudioChunk(
                            seqNo = seqNo++,
                            sampleRate = sampleRate,
                            pcmBytes = pcmBytes,
                            isLast = false,
                        ),
                    )
                    if (!sent.isSuccess || cancelFlag.get()) {
                        backend.cancel()
                        false
                    } else {
                        true
                    }
                }

                val wallMs = (System.nanoTime() - wallStartNs) / 1_000_000L
                val actualAudioMs = if (sampleRate > 0) (totalSamples * 1000L) / sampleRate else 0L
                val firstChunkMs = if (firstChunkNs > 0L) (firstChunkNs - wallStartNs) / 1_000_000L else wallMs

                lastStageProfile = IrodoriStageProfile(
                    uttId = request.uttId,
                    segIndex = request.segIndex,
                    textChars = request.text.length,
                    tokenCount = stats?.tokens ?: 0,
                    predictedFrames = stats?.frames ?: 0,
                    steps = stats?.steps ?: backend.defaultSteps,
                    streamingDecode = !effectiveFast,
                    streamChunkFrames = 0,
                    streamOverlapFrames = 0,
                    tokMs = 0L,
                    textMs = stats?.textMs ?: 0L,
                    capMs = 0L,
                    capCached = false,
                    durMs = stats?.durMs ?: 0L,
                    ctxMs = stats?.prepareMs ?: 0L,
                    ditTotalMs = stats?.ditMs ?: 0L,
                    decFirstWindowMs = if (effectiveFast) (stats?.codecMs ?: 0L) else firstChunkMs,
                    decTotalMs = stats?.codecMs ?: 0L,
                    decWindows = seqNo,
                    spkLockMs = 0L,
                    spkLockedUsed = activeVoiceGgufName != null,
                    totalPipelineMs = stats?.totalMs?.takeIf { it > 0L } ?: wallMs,
                    audioMs = stats?.audioMs?.takeIf { it > 0L } ?: actualAudioMs,
                    sampleRate = stats?.sampleRate?.takeIf { it > 0 } ?: sampleRate,
                    decoderLabel = stats?.decoder ?: if (effectiveFast) "fast-24k" else "codec-48k",
                    submodelProviders = mapOf("native" to "irodori-cpu:${runtimeConfig.irodoriCpuPrecision}"),
                )

                if (!cancelFlag.get()) {
                    if (seqNo > 0) {
                        check(anyNonSilent) {
                            "irodori-cpu produced near-zero digital silence (model=${resolvedFiles?.mainModel?.name})"
                        }
                    }
                    trySend(
                        PcmAudioChunk(
                            seqNo = seqNo,
                            sampleRate = sampleRate,
                            pcmBytes = ByteArray(0),
                            isLast = true,
                        ),
                    )
                    completedNormally = true
                }
                close()
            } catch (t: Throwable) {
                if (cancelFlag.get()) close() else close(t)
            }
        }

        awaitClose {
            if (!completedNormally) {
                cancelFlag.set(true)
                backend.cancel()
            }
        }
    }

    override suspend fun release() = withContext(Dispatchers.IO) {
        initialized = false
        resolvedFiles = null
        activeVoiceGgufName = null
        lastStageProfile = null
        backend.close()
    }

    private fun resolveCaptionAndStyle(request: EngineSynthesisRequest): Pair<String, String> {
        val reqInstruct = request.styleInstruct?.trim().orEmpty()
        if (reqInstruct.isNotEmpty()) {
            // Support optional "voice:<caption...>\nstyle:<style...>" or plain voice caption
            val styleLine = reqInstruct.lineSequence().firstOrNull { it.startsWith("style:", ignoreCase = true) }
            val voiceLine = reqInstruct.lineSequence().firstOrNull { it.startsWith("voice:", ignoreCase = true) }
            if (styleLine != null || voiceLine != null) {
                val cap = voiceLine?.substringAfter(':')?.trim().orEmpty()
                val sty = styleLine?.substringAfter(':')?.trim().orEmpty()
                return cap to sty
            }
            // If a .voice.gguf is active, treat request.styleInstruct as v5 style instruction (compatible with reference voice)
            return if (activeVoiceGgufName != null) {
                "" to reqInstruct
            } else {
                reqInstruct to activeStyleInstruct.orEmpty()
            }
        }
        val reqVoiceCaption = EngineVoiceCatalog.resolveIrodoriCaption(request.voiceId, "")
        val effectiveCaption = reqVoiceCaption ?: activeVoiceCaption.orEmpty()
        return effectiveCaption to activeStyleInstruct.orEmpty()
    }

    companion object {
        const val ENGINE_ID = "irodori-cpu-native"
        const val DEFAULT_PRECISION = "int8,text=bf16"
        private const val DEFAULT_SESSION_SEED = 42L
        private const val DIGITAL_SILENCE_RMS_THRESHOLD = 1e-4

        fun resolveModelFiles(dir: File): ResolvedIrodoriCpuFiles {
            val allGguf = dir.walkTopDown()
                .maxDepth(3)
                .filter { it.isFile && it.extension.equals("gguf", ignoreCase = true) }
                .toList()

            val fastDecoder = allGguf.firstOrNull { f ->
                val n = f.name.lowercase()
                n == "fast-24k.gguf" || (n.contains("fast") && (n.contains("24k") || n.contains("decoder")))
            }
            val voiceFiles = allGguf.filter { f ->
                val n = f.name.lowercase()
                val parentName = f.parentFile?.name?.lowercase().orEmpty()
                n.endsWith(".voice.gguf") || parentName == "voices"
            }.sortedBy { it.name.lowercase() }

            val voiceSet = voiceFiles.map { it.absolutePath }.toSet()
            val modelCandidates = allGguf.filter { f ->
                f.absolutePath != fastDecoder?.absolutePath && f.absolutePath !in voiceSet
            }

            require(modelCandidates.isNotEmpty()) {
                "No Irodori-TTS GGUF model found in ${dir.absolutePath}. " +
                    "Download sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF (Irodori-TTS-1.3B-PDD-2step-v5-Q8_0.gguf)."
            }

            // Priority: PDD-2step > PDD-4step > MF > largest .gguf
            val mainModel = modelCandidates.sortedWith(
                compareBy<File>(
                    { candidatePriority(it.name.lowercase()) },
                    { -it.length() },
                ),
            ).first()

            return ResolvedIrodoriCpuFiles(
                mainModel = mainModel,
                fastDecoder = fastDecoder,
                voiceFiles = voiceFiles,
            )
        }

        private fun candidatePriority(lowerName: String): Int = when {
            lowerName.contains("pdd") && lowerName.contains("2step") -> 0
            lowerName.contains("pdd") && lowerName.contains("4step") -> 1
            lowerName.contains("-mf") || lowerName.contains("meanflow") -> 2
            lowerName.contains("v5") -> 3
            else -> 4
        }

        internal fun voiceStem(file: File): String {
            val n = file.name
            return when {
                n.endsWith(".voice.gguf", ignoreCase = true) -> n.dropLast(".voice.gguf".length)
                n.endsWith(".gguf", ignoreCase = true) -> n.dropLast(".gguf".length)
                else -> file.nameWithoutExtension
            }
        }

        internal fun floatToPcm16Le(samples: FloatArray): ByteArray {
            // Aratako/Irodori-TTS #92: scale full-scale overshoots uniformly by peak to avoid PCM clipping
            var peak = 0.0f
            for (s in samples) {
                val a = kotlin.math.abs(s)
                if (a.isFinite() && a > peak) peak = a
            }
            val gain = if (peak > 1.0f) 1.0f / peak else 1.0f
            val out = ByteArray(samples.size * 2)
            val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
            for (s in samples) {
                val scaled = if (s.isFinite()) (s * gain).coerceIn(-1.0f, 1.0f) else 0.0f
                bb.putShort((scaled * 32767.0f).roundToInt().toShort())
            }
            return out
        }

        private fun computeRms(samples: FloatArray): Double {
            if (samples.isEmpty()) return 0.0
            var sumSq = 0.0
            for (s in samples) sumSq += s.toDouble() * s.toDouble()
            return sqrt(sumSq / samples.size)
        }
    }
}
