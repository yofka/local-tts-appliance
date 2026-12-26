package com.wearai.localtts.client.audio

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import com.wearai.localtts.protocol.TtsProtocolConstants
import java.io.ByteArrayOutputStream

/**
 * Abstraction for streaming PCM16LE audio playback, enabling pure-JVM unit/E2E tests
 * alongside the Android `AudioTrack` (`MODE_STREAM`) production implementation.
 */
interface PcmAudioSink {
    fun onStreamStart(sampleRate: Int)
    fun writePcm(pcmBytes: ByteArray)
    fun onStreamComplete()
    fun interrupt()
    fun release()
}

/**
 * Low-latency Android `AudioTrack (MODE_STREAM)` player tuned for Bluetooth headset output:
 *  - Dynamically reconfigures if sampleRate switches (e.g. 24 kHz Qwen3-TTS <-> 44.1 kHz ZONOS3-Mini).
 *  - Uses a small configurable pre-roll jitter buffer (default 100 ms) before starting playback
 *    to prevent Bluetooth A2DP underrun clicks.
 *  - Supports sub-10ms barge-in `interrupt()` via `pause()` + `flush()`.
 */
class PcmAudioTrackPlayer(
    private val preRollMs: Int = 100,
    private val onPlaybackStarted: (() -> Unit)? = null,
) : PcmAudioSink {

    private val lock = Any()
    private var track: AudioTrack? = null
    private var currentSampleRate: Int = 0
    private var isPlaying: Boolean = false
    private val preRollBuffer = ByteArrayOutputStream()

    override fun onStreamStart(sampleRate: Int) = synchronized(lock) {
        val sr = if (sampleRate > 0) sampleRate else TtsProtocolConstants.DEFAULT_SAMPLE_RATE
        if (track == null || currentSampleRate != sr) {
            releaseTrackLocked()
            track = createAudioTrack(sr)
            currentSampleRate = sr
            isPlaying = false
            preRollBuffer.reset()
        }
    }

    override fun writePcm(pcmBytes: ByteArray) {
        synchronized(lock) {
            if (pcmBytes.isEmpty()) return
            if (track == null) {
                onStreamStart(TtsProtocolConstants.DEFAULT_SAMPLE_RATE)
            }
            val activeTrack = track ?: return

            if (!isPlaying) {
                preRollBuffer.write(pcmBytes)
                val preRollThresholdBytes = (currentSampleRate * 2 * preRollMs) / 1000
                if (preRollBuffer.size() >= preRollThresholdBytes) {
                    flushPreRollAndPlayLocked(activeTrack)
                }
            } else {
                activeTrack.write(pcmBytes, 0, pcmBytes.size, AudioTrack.WRITE_BLOCKING)
            }
        }
    }

    override fun onStreamComplete() = synchronized(lock) {
        val activeTrack = track ?: return
        if (!isPlaying && preRollBuffer.size() > 0) {
            flushPreRollAndPlayLocked(activeTrack)
        }
    }

    override fun interrupt() = synchronized(lock) {
        preRollBuffer.reset()
        val activeTrack = track ?: return
        runCatching {
            if (activeTrack.playState == AudioTrack.PLAYSTATE_PLAYING) {
                activeTrack.pause()
            }
            activeTrack.flush()
        }
        isPlaying = false
    }

    override fun release() = synchronized(lock) {
        preRollBuffer.reset()
        releaseTrackLocked()
    }

    private fun flushPreRollAndPlayLocked(activeTrack: AudioTrack) {
        val buffered = preRollBuffer.toByteArray()
        preRollBuffer.reset()
        activeTrack.play()
        isPlaying = true
        onPlaybackStarted?.invoke()
        if (buffered.isNotEmpty()) {
            activeTrack.write(buffered, 0, buffered.size, AudioTrack.WRITE_BLOCKING)
        }
    }

    private fun releaseTrackLocked() {
        runCatching {
            track?.pause()
            track?.flush()
            track?.release()
        }
        track = null
        currentSampleRate = 0
        isPlaying = false
    }

    private fun createAudioTrack(sampleRate: Int): AudioTrack {
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(sampleRate / 5)

        return AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANT)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .build(),
            )
            .setBufferSizeInBytes(minBuf * 3)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
            .build()
    }
}
