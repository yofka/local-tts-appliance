package com.wearai.localtts.server.engine

import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.min
import kotlin.math.sin

/**
 * Zero-dependency streaming PCM engine for verifying USB/Wi-Fi transport,
 * jitter buffers, and barge-in cancellation before placing multi-GB model weights.
 */
class MockPcmTtsEngine(
    private val simulatedTtfaMs: Long = 80L,
    private val chunkDurationMs: Int = 80,
    private val chunkComputeDelayMs: Long = 20L,
    private val sampleRate: Int = TtsProtocolConstants.DEFAULT_SAMPLE_RATE,
) : TtsEngine {

    override val id: String = "mock-pcm"

    override val capabilities: EngineCapabilities = EngineCapabilities(
        supportedLanguages = setOf("auto", "ja", "en", "zh", "ko"),
        nativeSampleRate = sampleRate,
        supportsStyleInstruct = true,
        supportsStreaming = true,
        requiresReferenceAudio = false,
    )

    @Volatile
    override var isReady: Boolean = false
        private set

    @Volatile
    private var activeVoiceId: String = "mock_baritone"

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) {
        if (config.defaultVoiceId.isNotBlank()) {
            activeVoiceId = config.defaultVoiceId
        }
        isReady = true
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) {
        activeVoiceId = profile.id
    }

    fun setActiveVoice(voiceId: String) {
        if (voiceId.isNotBlank()) {
            activeVoiceId = voiceId
        }
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = flow {
        check(isReady) { "MockPcmTtsEngine not initialized" }
        if (cancelFlag.get()) return@flow

        if (simulatedTtfaMs > 0) {
            delay(simulatedTtfaMs)
        }
        if (cancelFlag.get()) return@flow

        // Estimate speech duration from text length (~90ms per character, clamped 320ms..4000ms)
        val totalAudioMs = (request.text.length * 90).coerceIn(320, 4_000)
        val totalChunks = ((totalAudioMs + chunkDurationMs - 1) / chunkDurationMs).coerceAtLeast(1)
        val samplesPerChunk = (sampleRate * chunkDurationMs) / 1000
        val effectiveVoice = request.voiceId
            .takeIf { it.isNotBlank() && it != "default" && it != VoiceProfileStore.DEFAULT_MOCK_VOICE_ID }
            ?: activeVoiceId
        val baseFreqHz = when (effectiveVoice.lowercase()) {
            "mock_alto" -> 220.0
            "mock_soprano" -> 290.0
            "mock_bass" -> 105.0
            "mock_baritone" -> 145.0
            else -> when {
                request.language.equals("en", ignoreCase = true) -> 175.0
                else -> 145.0
            }
        }

        var sampleCursor = 0L
        for (seq in 0 until totalChunks) {
            if (cancelFlag.get()) return@flow

            val pcm = ByteArray(samplesPerChunk * 2)
            val buf = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN)
            // Gentle syllable-like amplitude modulation at ~4 Hz so playback sounds natural in tests
            for (i in 0 until samplesPerChunk) {
                val t = (sampleCursor + i).toDouble() / sampleRate.toDouble()
                val mod = 0.55 + 0.45 * sin(2.0 * PI * 4.0 * t)
                val carrier = 0.7 * sin(2.0 * PI * baseFreqHz * t) + 0.3 * sin(2.0 * PI * (baseFreqHz * 2.0) * t)
                val fadeOut = if (seq == totalChunks - 1 && i > samplesPerChunk - 120) {
                    (samplesPerChunk - i) / 120.0
                } else {
                    1.0
                }
                val value = (0.28 * mod * carrier * fadeOut).coerceIn(-1.0, 1.0)
                buf.putShort((value * Short.MAX_VALUE).toInt().toShort())
            }
            sampleCursor += samplesPerChunk

            emit(
                PcmAudioChunk(
                    seqNo = seq,
                    sampleRate = sampleRate,
                    pcmBytes = pcm,
                    isLast = (seq == totalChunks - 1),
                ),
            )

            if (seq < totalChunks - 1 && chunkComputeDelayMs > 0) {
                val step = min(chunkComputeDelayMs, 20L)
                var waited = 0L
                while (waited < chunkComputeDelayMs && !cancelFlag.get()) {
                    delay(step)
                    waited += step
                }
            }
        }
    }

    override suspend fun release() {
        isReady = false
    }
}
