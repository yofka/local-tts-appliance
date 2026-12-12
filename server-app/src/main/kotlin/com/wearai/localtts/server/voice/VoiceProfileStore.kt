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
        if (!voicesDir.exists()) return
        voicesDir.listFiles { f -> f.isFile && f.extension.equals("wav", ignoreCase = true) }
            ?.sortedBy { it.name }
            ?.forEach { wav ->
                val id = wav.nameWithoutExtension
                val transcriptFile = File(voicesDir, "$id.txt")
                profiles[id] = VoiceProfile(
                    id = id,
                    displayName = id.replace('_', ' ').replaceFirstChar { it.uppercase() },
                    language = "multilingual",
                    referenceWavPath = wav,
                    referenceTranscript = if (transcriptFile.isFile) transcriptFile.readText().trim() else null,
                )
            }
    }

    fun listProfiles(): List<VoiceProfile> = profiles.values.toList()

    fun listVoiceInfos(): List<VoiceInfo> = profiles.values.map { it.toVoiceInfo(ready = true) }

    fun get(voiceId: String): VoiceProfile {
        if (voiceId == "default") {
            return profiles[activeVoiceId] ?: profiles.values.first()
        }
        return profiles[voiceId] ?: profiles[activeVoiceId] ?: profiles.values.first()
    }

    fun setActive(voiceId: String): VoiceProfile {
        val profile = profiles[voiceId]
            ?: throw IllegalArgumentException("Unknown voice profile '$voiceId'")
        activeVoiceId = profile.id
        return profile
    }

    companion object {
        const val DEFAULT_MOCK_VOICE_ID = "baritone_warm_default"
    }
}
