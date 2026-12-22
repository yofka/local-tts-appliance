package com.wearai.localtts.chibi

import android.content.Context

enum class ChibiReaderMode(val id: String, val label: String) {
    CHIBI_YOMI("chibi-yomi", "chibi-yomi (約10MB・最軽量)"),
    MECARI("mecari", "Google Mecari (約25MB・辞書)"),
    ;

    companion object {
        fun fromId(raw: String?): ChibiReaderMode =
            entries.firstOrNull { it.id.equals(raw, ignoreCase = true) } ?: CHIBI_YOMI
    }
}

data class ChibiConfig(
    val voiceId: String = DEFAULT_VOICE_ID,
    val readerMode: ChibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
    val speechSpeed: Float = 1.0f,
    val idleUnloadSec: Int = 60,
) {
    companion object {
        const val DEFAULT_VOICE_ID = "yamato"
        val BUILTIN_VOICES = listOf("yamato", "mio")
    }
}

class ChibiPrefs(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun load(): ChibiConfig = ChibiConfig(
        voiceId = prefs.getString(KEY_VOICE_ID, ChibiConfig.DEFAULT_VOICE_ID)
            ?.takeIf { it.isNotBlank() } ?: ChibiConfig.DEFAULT_VOICE_ID,
        readerMode = ChibiReaderMode.fromId(prefs.getString(KEY_READER_MODE, ChibiReaderMode.CHIBI_YOMI.id)),
        speechSpeed = prefs.getFloat(KEY_SPEED, 1.0f).coerceIn(0.5f, 1.8f),
        idleUnloadSec = prefs.getInt(KEY_IDLE_UNLOAD_SEC, 60).coerceIn(0, 600),
    )

    fun save(config: ChibiConfig) {
        prefs.edit()
            .putString(KEY_VOICE_ID, config.voiceId)
            .putString(KEY_READER_MODE, config.readerMode.id)
            .putFloat(KEY_SPEED, config.speechSpeed.coerceIn(0.5f, 1.8f))
            .putInt(KEY_IDLE_UNLOAD_SEC, config.idleUnloadSec.coerceIn(0, 600))
            .apply()
    }

    companion object {
        private const val PREFS_NAME = "chibi_tts_engine_prefs"
        private const val KEY_VOICE_ID = "voice_id"
        private const val KEY_READER_MODE = "reader_mode"
        private const val KEY_SPEED = "speech_speed"
        private const val KEY_IDLE_UNLOAD_SEC = "idle_unload_sec"
    }
}
