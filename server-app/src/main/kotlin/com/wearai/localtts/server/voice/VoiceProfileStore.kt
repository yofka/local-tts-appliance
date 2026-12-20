package com.wearai.localtts.server.voice

import com.wearai.localtts.protocol.VoiceInfo
import com.wearai.localtts.server.engine.VoiceProfile
import java.io.File

/**
 * Manages original compliance-safe speaker reference WAV files (e.g. Qwen3-TTS VoiceDesign
 * outputs) stored under `filesDir/voices/` on Terminal B.
 */
class VoiceProfileStore(
    private val voicesDir: File,
    private val extraVoicesDirs: List<File> = emptyList(),
) {
    private val profiles = linkedMapOf<String, VoiceProfile>()

    @Volatile
    var activeVoiceId: String = DEFAULT_MOCK_VOICE_ID
        private set

    init {
        profiles[DEFAULT_MOCK_VOICE_ID] = VoiceProfile(
            id = DEFAULT_MOCK_VOICE_ID,
            displayName = "Default Warm Baritone (Built-in)",
            language = "multilingual",
            referenceWavPath = null,
        )
        scanDirectory()
    }

    fun scanDirectory() {
        val dirs = buildList {
            add(voicesDir)
            extraVoicesDirs.forEach { d ->
                if (d.absolutePath != voicesDir.absolutePath) add(d)
            }
        }
        val discovered = linkedMapOf<String, VoiceProfile>()
        discovered[DEFAULT_MOCK_VOICE_ID] = VoiceProfile(
            id = DEFAULT_MOCK_VOICE_ID,
            displayName = "Default Warm Baritone (Built-in)",
            language = "multilingual",
            referenceWavPath = null,
        )
        dirs.forEach { dir ->
            if (!dir.exists()) return@forEach
            dir.listFiles { f -> f.isFile && f.extension.equals("wav", ignoreCase = true) }
                ?.sortedBy { it.name }
                ?.forEach { wav ->
                    val id = wav.nameWithoutExtension
                    if (!discovered.containsKey(id)) {
                        val transcriptFile = File(dir, "$id.txt")
                        discovered[id] = VoiceProfile(
                            id = id,
                            displayName = id.replace('_', ' ').replaceFirstChar { it.uppercase() },
                            language = "multilingual",
                            referenceWavPath = wav,
                            referenceTranscript = if (transcriptFile.isFile) transcriptFile.readText().trim() else null,
                        )
                    }
                }
        }
        synchronized(profiles) {
            profiles.clear()
            profiles.putAll(discovered)
            if (!profiles.containsKey(activeVoiceId)) {
                activeVoiceId = DEFAULT_MOCK_VOICE_ID
            }
        }
    }

    fun listProfiles(): List<VoiceProfile> = synchronized(profiles) { profiles.values.toList() }

    fun listVoiceInfos(): List<VoiceInfo> = synchronized(profiles) {
        profiles.values.map { it.toVoiceInfo(ready = true) }
    }

    fun get(voiceId: String): VoiceProfile = synchronized(profiles) {
        if (voiceId == "default") {
            return profiles[activeVoiceId] ?: profiles.values.first()
        }
        profiles[voiceId] ?: profiles[activeVoiceId] ?: profiles.values.first()
    }

    fun findOrNull(voiceId: String): VoiceProfile? = synchronized(profiles) {
        profiles[voiceId]
    }

    fun setActive(voiceId: String): VoiceProfile = synchronized(profiles) {
        val profile = profiles[voiceId]
            ?: throw IllegalArgumentException("Unknown voice profile '$voiceId'")
        activeVoiceId = profile.id
        profile
    }

    companion object {
        const val DEFAULT_MOCK_VOICE_ID = "baritone_warm_default"
    }
}
