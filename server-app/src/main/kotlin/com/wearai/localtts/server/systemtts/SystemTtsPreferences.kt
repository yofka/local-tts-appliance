package com.wearai.localtts.server.systemtts

import android.content.Context
import android.content.SharedPreferences
import com.wearai.localtts.server.engine.AndroidSystemTtsSource
import com.wearai.localtts.server.engine.ChibiReaderMode
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeBridge
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.LlamaCppNativeBridge
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.NeuTtsNativeBridge
import com.wearai.localtts.server.engine.PhononNativeBridge
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.PokkaNativeBridge
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.ResolvedVoiceSelection
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.util.Locale

data class ResolvedSystemTtsConfig(
    val launchParams: EngineLaunchParams,
    val isAutoDetected: Boolean,
)

enum class IdleUnloadOption(
    val timeoutMs: Long,
    val label: String,
) {
    NEVER(0L, "解放しない (既定・逼迫時のみ)"),
    FIVE_MINUTES(5L * 60_000L, "5分"),
    FIFTEEN_MINUTES(15L * 60_000L, "15分"),
    THIRTY_MINUTES(30L * 60_000L, "30分"),
    ;

    companion object {
        fun fromTimeoutMs(ms: Long): IdleUnloadOption =
            entries.firstOrNull { it.timeoutMs == ms } ?: NEVER
    }
}

/**
 * Pure-Kotlin auto-detection selector for initial System TTS startup when the user
 * has not explicitly saved an engine configuration yet.
 *
 * Explicit priority order (also shown in the in-app System TTS card):
 *  1. `irodori-tts-onnx`
 *  2. `chibi-tts`
 *  3. `phonon-40m-ja`
 *  4. `irodori-cpu-native`
 *  5. `google-tts-vc`
 *
 * `mock-pcm` is intentionally excluded from auto-detection and is only used when
 * explicitly saved by the user.
 */
object AutoDetectEngineSelector {

    val AUTO_DETECT_PRIORITY: List<String> = listOf(
        IrodoriTtsOnnxEngine.ENGINE_ID,
        PokkaTtsEngine.ENGINE_ID,
        NeuTtsMiniEngine.ENGINE_ID,
        ChibiTtsEngine.ENGINE_ID,
        SerifuTtsEngine.ENGINE_ID,
        PhononTtsEngine.ENGINE_ID,
        IrodoriCpuNativeEngine.ENGINE_ID,
        Lfm3AudioGgufEngine.ENGINE_ID,
        GoogleTtsSeedVcEngine.ENGINE_ID,
    )

    const val AUTO_DETECT_PRIORITY_LABEL: String =
        "Irodori ONNX → Pokka Mini → NeuTTS Mini 1 → chibi-tts → Serifu TTS → Phonon 40M → Irodori C++ → LFM3-Audio-2B → Google+SeedVC"

    fun resolveModelDir(engineId: String, modelsRootDirs: List<File>): File? {
        for (root in modelsRootDirs) {
            val dir = File(root, engineId)
            if (dir.isDirectory && (dir.list()?.isNotEmpty() == true)) {
                return dir
            }
        }
        return null
    }

    fun resolveChibiReadyMode(modelDir: File?): ChibiReaderMode? {
        if (modelDir == null || !modelDir.isDirectory) return null
        if (runCatching { ChibiTtsEngine.resolveModelFiles(modelDir, ChibiReaderMode.CHIBI_YOMI, false) }.isSuccess) {
            return ChibiReaderMode.CHIBI_YOMI
        }
        if (runCatching { ChibiTtsEngine.resolveModelFiles(modelDir, ChibiReaderMode.MECARI, false) }.isSuccess) {
            return ChibiReaderMode.MECARI
        }
        return null
    }

    fun isEngineReadyForAutoDetect(
        engineId: String,
        modelsRootDirs: List<File>,
        hasNativePhonon: Boolean,
        hasNativeIrodoriCpu: Boolean,
        hasExternalTtsEngine: Boolean,
        hasNativeNeuTts: Boolean = false,
        hasNativeLlamaCpp: Boolean = false,
        hasNativePokka: Boolean = false,
    ): Boolean {
        val dir = resolveModelDir(engineId, modelsRootDirs)
        return when (engineId) {
            IrodoriTtsOnnxEngine.ENGINE_ID -> {
                if (dir == null) return false
                val onnxCount = dir.walkTopDown()
                    .filter { it.isFile && it.extension.equals("onnx", ignoreCase = true) }
                    .count()
                onnxCount >= 3
            }
            NeuTtsMiniEngine.ENGINE_ID -> {
                if (!hasNativeNeuTts || dir == null) return false
                NeuTtsMiniEngine.findBackboneFile(dir) != null &&
                    NeuTtsMiniEngine.findDecoderFile(dir) != null &&
                    NeuTtsMiniEngine.hasJapaneseDictionary(dir)
            }
            PokkaTtsEngine.ENGINE_ID -> {
                if (!hasNativePokka || dir == null) return false
                PokkaTtsEngine.listInstalledVariants(dir).isNotEmpty()
            }
            ChibiTtsEngine.ENGINE_ID -> resolveChibiReadyMode(dir) != null
            SerifuTtsEngine.ENGINE_ID -> SerifuTtsEngine.isModelDirReady(dir)
            PhononTtsEngine.ENGINE_ID -> {
                if (!hasNativePhonon || dir == null) return false
                dir.listFiles()?.any { f ->
                    f.isFile && (f.extension.equals("gguf", ignoreCase = true) ||
                        f.extension.equals("safetensors", ignoreCase = true))
                } == true
            }
            IrodoriCpuNativeEngine.ENGINE_ID -> {
                if (!hasNativeIrodoriCpu || dir == null) return false
                dir.walkTopDown().any { f ->
                    f.isFile && f.extension.equals("gguf", ignoreCase = true) &&
                        !f.name.lowercase(Locale.ROOT).contains("fast-24k") &&
                        !f.name.lowercase(Locale.ROOT).contains("fast_24k")
                }
            }
            Lfm3AudioGgufEngine.ENGINE_ID -> {
                if (!hasNativeLlamaCpp || dir == null) return false
                Lfm3AudioGgufEngine.findBackboneFile(dir) != null &&
                    Lfm3AudioGgufEngine.findMmprojFile(dir) != null
            }
            GoogleTtsSeedVcEngine.ENGINE_ID -> hasExternalTtsEngine
            else -> false
        }
    }

    /**
     * Resolves the effective System TTS engine config:
     *  - If [explicitParams] is non-null, strictly returns it with `isAutoDetected = false`
     *    (no silent fallback to another engine if its model is missing).
     *  - Otherwise walks [AUTO_DETECT_PRIORITY] and returns the first ready engine.
     */
    fun resolveEffectiveConfig(
        explicitParams: EngineLaunchParams?,
        modelsRootDirs: List<File>,
        hasNativePhonon: Boolean,
        hasNativeIrodoriCpu: Boolean,
        hasExternalTtsEngine: Boolean,
        hasNativeNeuTts: Boolean = false,
        hasNativeLlamaCpp: Boolean = false,
        hasNativePokka: Boolean = false,
    ): ResolvedSystemTtsConfig? {
        if (explicitParams != null) {
            return ResolvedSystemTtsConfig(
                launchParams = explicitParams,
                isAutoDetected = false,
            )
        }
        for (engineId in AUTO_DETECT_PRIORITY) {
            if (
                isEngineReadyForAutoDetect(
                    engineId = engineId,
                    modelsRootDirs = modelsRootDirs,
                    hasNativePhonon = hasNativePhonon,
                    hasNativeIrodoriCpu = hasNativeIrodoriCpu,
                    hasExternalTtsEngine = hasExternalTtsEngine,
                    hasNativeNeuTts = hasNativeNeuTts,
                    hasNativeLlamaCpp = hasNativeLlamaCpp,
                    hasNativePokka = hasNativePokka,
                )
            ) {
                var params = EngineLaunchParams.recommendedForEngine(engineId)
                if (engineId == ChibiTtsEngine.ENGINE_ID) {
                    val detectedMode = resolveChibiReadyMode(resolveModelDir(engineId, modelsRootDirs))
                    if (detectedMode != null) {
                        params = params.copy(chibiReaderMode = detectedMode)
                    }
                }
                return ResolvedSystemTtsConfig(
                    launchParams = params,
                    isAutoDetected = true,
                )
            }
        }
        return null
    }
}

/**
 * Persists System TTS settings in the shared `local_tts_server_prefs` SharedPreferences
 * alongside voice selections managed by [com.wearai.localtts.server.ui.MainActivity].
 */
class SystemTtsPreferences(
    private val context: Context,
) {
    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    fun hasExplicitConfig(): Boolean =
        prefs.getBoolean(KEY_HAS_EXPLICIT_CONFIG, false) && loadExplicitLaunchParams() != null

    fun loadExplicitLaunchParams(): EngineLaunchParams? {
        val raw = prefs.getString(KEY_LAUNCH_PARAMS_JSON, "").orEmpty()
        if (raw.isBlank()) return null
        return runCatching { json.decodeFromString<EngineLaunchParams>(raw) }.getOrNull()
    }

    fun saveLaunchParams(params: EngineLaunchParams, markExplicit: Boolean = true) {
        val encoded = json.encodeToString(params)
        prefs.edit()
            .putString(KEY_LAUNCH_PARAMS_JSON, encoded)
            .apply {
                if (markExplicit) putBoolean(KEY_HAS_EXPLICIT_CONFIG, true)
            }
            .apply()
    }

    fun clearExplicitConfig() {
        prefs.edit()
            .remove(KEY_LAUNCH_PARAMS_JSON)
            .putBoolean(KEY_HAS_EXPLICIT_CONFIG, false)
            .apply()
    }

    fun loadIdleUnloadTimeoutMs(): Long =
        prefs.getLong(KEY_IDLE_UNLOAD_TIMEOUT_MS, IdleUnloadOption.NEVER.timeoutMs)

    fun saveIdleUnloadTimeoutMs(timeoutMs: Long) {
        prefs.edit()
            .putLong(KEY_IDLE_UNLOAD_TIMEOUT_MS, timeoutMs.coerceAtLeast(0L))
            .apply()
    }

    fun loadSelectedVoicesByEngine(): Map<String, String> {
        val raw = prefs.getString(KEY_SELECTED_VOICES_JSON, "").orEmpty()
        if (raw.isBlank()) return emptyMap()
        return runCatching { json.decodeFromString<Map<String, String>>(raw) }.getOrDefault(emptyMap())
    }

    fun loadIrodoriCustomCaption(): String =
        prefs.getString(KEY_IRODORI_CAPTION, "").orEmpty()

    fun loadSeedVcReferenceVoiceId(): String =
        prefs.getString(KEY_SEED_VC_REF_VOICE, "").orEmpty()

    fun resolvePersistedVoiceSelection(engineId: String): ResolvedVoiceSelection {
        val selectedMap = loadSelectedVoicesByEngine()
        val selectedId = selectedMap[engineId]?.takeIf { it.isNotBlank() }
            ?: EngineVoiceCatalog.defaultVoiceIdFor(engineId)
        val customCaption = loadIrodoriCustomCaption()
        val stylePrompt = when (engineId) {
            IrodoriTtsOnnxEngine.ENGINE_ID,
            IrodoriCpuNativeEngine.ENGINE_ID,
            -> EngineVoiceCatalog.resolveIrodoriCaption(selectedId, customCaption)
            else -> null
        }
        val refId = if (engineId == GoogleTtsSeedVcEngine.ENGINE_ID) loadSeedVcReferenceVoiceId() else ""
        return ResolvedVoiceSelection(
            engineId = engineId,
            voiceId = selectedId.ifBlank { "default" },
            displayLabel = selectedId.ifBlank { "default" },
            styleInstruct = stylePrompt,
            vcReferenceVoiceId = refId,
        )
    }

    fun modelsRootDirs(): List<File> {
        val internalRoot = File(context.applicationContext.filesDir, "models")
        val externalRoot = context.applicationContext.getExternalFilesDir(null)?.let { File(it, "models") }
        return listOfNotNull(internalRoot, externalRoot).distinctBy { it.absolutePath }
    }

    fun voiceDirs(): List<File> {
        val internalVoices = File(context.applicationContext.filesDir, "voices")
        val externalVoices = context.applicationContext.getExternalFilesDir(null)?.let { File(it, "voices") }
        return listOfNotNull(internalVoices, externalVoices).distinctBy { it.absolutePath }
    }

    fun resolveEffectiveConfig(): ResolvedSystemTtsConfig? {
        val explicit = if (prefs.getBoolean(KEY_HAS_EXPLICIT_CONFIG, false)) {
            loadExplicitLaunchParams()
        } else {
            null
        }
        val hasPhonon = PhononNativeBridge.isNativeLoaded && runCatching { PhononNativeBridge.nativeIsPhononLinked() }.getOrDefault(false)
        val hasNeuTts = NeuTtsNativeBridge.isNativeLoaded && runCatching { NeuTtsNativeBridge.nativeIsNeuTtsLinked() }.getOrDefault(false)
        val hasPokka = PokkaNativeBridge.isNativeLoaded && runCatching { PokkaNativeBridge.nativeIsPokkaLinked() }.getOrDefault(false)
        val hasLlamaCpp = LlamaCppNativeBridge.isNativeLoaded && runCatching { LlamaCppNativeBridge.nativeIsLinked() }.getOrDefault(false)
        val hasIrodoriCpu = IrodoriCpuNativeBridge.isNativeLoaded && runCatching { IrodoriCpuNativeBridge.nativeIsLinked() }.getOrDefault(false)
        val hasExternalTts = AndroidSystemTtsSource.resolveExternalTtsEnginePackage(context.applicationContext) != null

        val resolved = AutoDetectEngineSelector.resolveEffectiveConfig(
            explicitParams = explicit,
            modelsRootDirs = modelsRootDirs(),
            hasNativePhonon = hasPhonon,
            hasNativeIrodoriCpu = hasIrodoriCpu,
            hasExternalTtsEngine = hasExternalTts,
            hasNativeNeuTts = hasNeuTts,
            hasNativeLlamaCpp = hasLlamaCpp,
            hasNativePokka = hasPokka,
        ) ?: return null

        val voice = resolvePersistedVoiceSelection(resolved.launchParams.engineId)
        val enriched = resolved.launchParams.copy(
            selectedVoiceId = voice.voiceId,
            customVoicePrompt = loadIrodoriCustomCaption(),
            vcReferenceVoiceId = voice.vcReferenceVoiceId,
        )
        return resolved.copy(launchParams = enriched)
    }

    companion object {
        const val PREFS_NAME = "local_tts_server_prefs"
        private const val KEY_LAUNCH_PARAMS_JSON = "system_tts_launch_params_json"
        private const val KEY_HAS_EXPLICIT_CONFIG = "system_tts_has_explicit_config"
        private const val KEY_IDLE_UNLOAD_TIMEOUT_MS = "system_tts_idle_unload_ms"

        // Existing keys owned by MainActivity / VoiceCatalogManager
        const val KEY_SELECTED_VOICES_JSON = "selected_voices_by_engine"
        const val KEY_IRODORI_CAPTION = "irodori_custom_caption"
        const val KEY_SEED_VC_REF_VOICE = "seed_vc_reference_voice_id"
    }
}
