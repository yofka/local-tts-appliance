package com.wearai.localtts.chibi

import android.content.Context
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File

enum class ChibiReaderMode(val id: String, val label: String) {
    CHIBI_YOMI("chibi-yomi", "chibi-yomi (約10MB・最軽量)"),
    ;

    companion object {
        fun fromId(raw: String?): ChibiReaderMode = CHIBI_YOMI
    }
}

enum class ChibiBackendMode(val id: String, val chipLabel: String, val summary: String) {
    NATIVE_ARM64(
        id = "native-arm64",
        chipLabel = "ARM64 ネイティブ (超省メモリ)",
        summary = "Rust JNI 直接実行・V8 なし (0 MB)・超高速起動",
    ),
    WASM_V8(
        id = "wasm-v8",
        chipLabel = "Wasm / V8 (従来互換)",
        summary = "WebView V8 サンドボックス実行 (互換モード)",
    ),
    ;

    companion object {
        fun fromId(raw: String?): ChibiBackendMode =
            entries.firstOrNull { it.id.equals(raw, ignoreCase = true) } ?: NATIVE_ARM64
    }
}

@Serializable
data class ChibiConfig(
    val voiceId: String = DEFAULT_VOICE_ID,
    val backendMode: ChibiBackendMode = ChibiBackendMode.NATIVE_ARM64,
    val speechSpeed: Float = 1.0f,
    val idleUnloadSec: Int = DEFAULT_IDLE_UNLOAD_SEC,
    val preferredTtsFileName: String = "",
) {
    val readerMode: ChibiReaderMode get() = ChibiReaderMode.CHIBI_YOMI

    companion object {
        const val DEFAULT_VOICE_ID = "yamato"
        const val DEFAULT_IDLE_UNLOAD_SEC = 15
        val BUILTIN_VOICES = listOf("yamato", "mio")
    }
}

@Serializable
data class ChibiRuntimeStatus(
    val diagnostics: String = "待機中 (V8解放済み)",
    val loaded: Boolean = false,
    val availableVoices: List<String> = ChibiConfig.BUILTIN_VOICES,
    val servicePssMb: Double = 0.0,
    val lastSynthSummary: String? = null,
    val lastError: String? = null,
    val updatedAtMs: Long = 0L,
)

/**
 * Multi-process safe configuration & live runtime status store backed by atomic JSON files
 * inside [Context.getFilesDir] so `:ui` (`ChibiSettingsActivity`) and the default TTS service
 * process (`ChibiSystemTtsService`) always stay strictly consistent without SharedPreferences caching issues.
 */
class ChibiPrefs(context: Context) {
    private val filesDir: File = context.applicationContext.filesDir
    private val configFile = File(filesDir, CONFIG_FILE_NAME)
    private val statusFile = File(filesDir, STATUS_FILE_NAME)
    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    fun load(): ChibiConfig = runCatching {
        if (!configFile.isFile) return ChibiConfig()
        val raw = configFile.readText(Charsets.UTF_8)
        val parsed = json.decodeFromString<ChibiConfig>(raw)
        parsed.copy(
            voiceId = parsed.voiceId.trim().ifBlank { ChibiConfig.DEFAULT_VOICE_ID },
            speechSpeed = parsed.speechSpeed.coerceIn(0.5f, 1.8f),
            idleUnloadSec = parsed.idleUnloadSec.coerceIn(0, 600),
            preferredTtsFileName = parsed.preferredTtsFileName.trim(),
        )
    }.getOrDefault(ChibiConfig())

    fun save(config: ChibiConfig) {
        val sanitized = config.copy(
            voiceId = config.voiceId.trim().ifBlank { ChibiConfig.DEFAULT_VOICE_ID },
            speechSpeed = config.speechSpeed.coerceIn(0.5f, 1.8f),
            idleUnloadSec = config.idleUnloadSec.coerceIn(0, 600),
            preferredTtsFileName = config.preferredTtsFileName.trim(),
        )
        atomicWrite(configFile, json.encodeToString(sanitized))
    }

    fun loadStatus(): ChibiRuntimeStatus = runCatching {
        if (!statusFile.isFile) return ChibiRuntimeStatus()
        json.decodeFromString<ChibiRuntimeStatus>(statusFile.readText(Charsets.UTF_8))
    }.getOrDefault(ChibiRuntimeStatus())

    fun saveStatus(status: ChibiRuntimeStatus) {
        atomicWrite(statusFile, json.encodeToString(status))
    }

    private fun atomicWrite(dest: File, content: String) {
        runCatching {
            dest.parentFile?.mkdirs()
            val tmp = File(dest.parentFile, "${dest.name}.${android.os.Process.myPid()}.tmp")
            tmp.writeText(content, Charsets.UTF_8)
            if (!tmp.renameTo(dest)) {
                dest.writeText(content, Charsets.UTF_8)
                tmp.delete()
            }
        }
    }

    companion object {
        private const val CONFIG_FILE_NAME = "chibi_config.json"
        private const val STATUS_FILE_NAME = "chibi_runtime_status.json"
    }
}
