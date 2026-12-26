package com.wearai.localtts.server.client

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.media.PlaybackParams
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

data class ReplayPlayerState(
    val activeRunId: Long? = null,
    val isPlaying: Boolean = false,
    val positionMs: Long = 0L,
    val durationMs: Long = 0L,
    val speed: Float = 1.0f,
    val continuousPlay: Boolean = false,
) {
    val progressFraction: Float
        get() = if (durationMs > 0L) (positionMs.toFloat() / durationMs.toFloat()).coerceIn(0f, 1f) else 0f
}

/**
 * Abstraction over Android [AudioTrack] so [RecordedAudioPlayer] can be unit-tested on JVM.
 */
interface ReplayAudioOutput {
    fun start(sampleRate: Int, speed: Float)
    fun setSpeed(speed: Float)
    fun write(pcmChunk: ByteArray, offset: Int, length: Int)
    fun stopAndRelease()
}

class AndroidReplayAudioOutput : ReplayAudioOutput {
    @Volatile
    private var track: AudioTrack? = null

    override fun start(sampleRate: Int, speed: Float) {
        stopAndRelease()
        val sr = sampleRate.coerceAtLeast(8_000)
        val minBuf = AudioTrack.getMinBufferSize(
            sr,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(sr / 10)
        val newTrack = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(sr)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .build(),
            )
            .setBufferSizeInBytes(minBuf * 2)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
        runCatching {
            newTrack.playbackParams = PlaybackParams().setSpeed(speed.coerceIn(0.5f, 2.0f))
        }
        newTrack.play()
        track = newTrack
    }

    override fun setSpeed(speed: Float) {
        val t = track ?: return
        runCatching {
            t.playbackParams = PlaybackParams().setSpeed(speed.coerceIn(0.5f, 2.0f))
        }
    }

    override fun write(pcmChunk: ByteArray, offset: Int, length: Int) {
        track?.write(pcmChunk, offset, length)
    }

    override fun stopAndRelease() {
        val t = track ?: return
        track = null
        runCatching { t.pause() }
        runCatching { t.flush() }
        runCatching { t.stop() }
        runCatching { t.release() }
    }
}

/**
 * Interactive PCM clip player supporting play/pause, arbitrary tap-to-seek,
 * playback speed (`0.75x / 1.0x / 1.25x / 1.5x`), live playhead progress,
 * and continuous-play completion callbacks.
 */
class RecordedAudioPlayer(
    private val scope: CoroutineScope,
    private val outputFactory: () -> ReplayAudioOutput = { AndroidReplayAudioOutput() },
) {
    private val _state = MutableStateFlow(ReplayPlayerState())
    val state: StateFlow<ReplayPlayerState> = _state.asStateFlow()

    private val lock = Any()
    private var playJob: Job? = null
    private var activeOutput: ReplayAudioOutput? = null

    private var loadedRunId: Long? = null
    private var loadedPcm: ByteArray? = null
    private var loadedSampleRate: Int = 24_000
    private var currentByteOffset: Int = 0
    private var completionCallback: ((Long) -> Unit)? = null

    fun play(
        runId: Long,
        pcm: ByteArray,
        sampleRate: Int,
        startFraction: Float = 0f,
        onCompleted: ((Long) -> Unit)? = null,
    ): Job? {
        if (pcm.isEmpty()) return null
        val sr = sampleRate.coerceAtLeast(8_000)
        val durationMs = bytesToMs(pcm.size, sr)
        val startOffset = alignEven((pcm.size * startFraction.coerceIn(0f, 0.99f)).toInt())
            .coerceIn(0, (pcm.size - 2).coerceAtLeast(0))

        synchronized(lock) {
            cancelJobLocked()
            loadedRunId = runId
            loadedPcm = pcm
            loadedSampleRate = sr
            currentByteOffset = startOffset
            completionCallback = onCompleted
            _state.value = _state.value.copy(
                activeRunId = runId,
                isPlaying = true,
                positionMs = bytesToMs(startOffset, sr),
                durationMs = durationMs,
            )
            return launchPlaybackLocked()
        }
    }

    fun pause() {
        synchronized(lock) {
            cancelJobLocked()
            if (_state.value.isPlaying) {
                _state.value = _state.value.copy(isPlaying = false)
            }
        }
    }

    fun resume(): Job? {
        synchronized(lock) {
            val pcm = loadedPcm ?: return null
            if (loadedRunId == null) return null
            if (currentByteOffset >= pcm.size - 2) {
                currentByteOffset = 0
            }
            cancelJobLocked()
            _state.value = _state.value.copy(
                isPlaying = true,
                positionMs = bytesToMs(currentByteOffset, loadedSampleRate),
            )
            return launchPlaybackLocked()
        }
    }

    fun togglePlayPause() {
        if (_state.value.isPlaying) {
            pause()
        } else {
            resume()
        }
    }

    fun seekTo(fraction: Float) {
        synchronized(lock) {
            val pcm = loadedPcm ?: return
            val clamped = fraction.coerceIn(0f, 1f)
            val newOffset = alignEven((pcm.size * clamped).toInt())
                .coerceIn(0, (pcm.size - 2).coerceAtLeast(0))
            val wasPlaying = _state.value.isPlaying
            currentByteOffset = newOffset
            _state.value = _state.value.copy(
                positionMs = bytesToMs(newOffset, loadedSampleRate),
            )
            if (wasPlaying) {
                cancelJobLocked()
                launchPlaybackLocked()
            }
        }
    }

    fun setSpeed(speed: Float) {
        val clamped = speed.coerceIn(0.5f, 2.0f)
        synchronized(lock) {
            _state.value = _state.value.copy(speed = clamped)
            activeOutput?.setSpeed(clamped)
        }
    }

    fun setContinuousPlay(enabled: Boolean) {
        _state.value = _state.value.copy(continuousPlay = enabled)
    }

    fun stop() {
        synchronized(lock) {
            cancelJobLocked()
            currentByteOffset = 0
            _state.value = _state.value.copy(
                activeRunId = null,
                isPlaying = false,
                positionMs = 0L,
                durationMs = 0L,
            )
            loadedRunId = null
            loadedPcm = null
            completionCallback = null
        }
    }

    private fun cancelJobLocked() {
        playJob?.cancel()
        playJob = null
        activeOutput?.stopAndRelease()
        activeOutput = null
    }

    private fun launchPlaybackLocked(): Job {
        val runId = loadedRunId!!
        val pcm = loadedPcm!!
        val sr = loadedSampleRate
        val startOffset = currentByteOffset
        val speed = _state.value.speed
        val onDone = completionCallback

        // ~40ms chunk size (aligned to 2 bytes) for smooth playhead updates
        val chunkBytes = alignEven(((sr * 2) / 25).coerceAtLeast(1024))

        val job = scope.launch(Dispatchers.IO) {
            val output = outputFactory()
            synchronized(lock) { activeOutput = output }
            var completedNaturally = false
            try {
                output.start(sr, speed)
                var offset = startOffset
                while (isActive && offset < pcm.size) {
                    val len = minOf(chunkBytes, pcm.size - offset)
                    output.write(pcm, offset, len)
                    offset += len
                    synchronized(lock) {
                        currentByteOffset = offset
                    }
                    _state.value = _state.value.copy(
                        positionMs = bytesToMs(offset, sr),
                    )
                }
                if (isActive && offset >= pcm.size) {
                    completedNaturally = true
                }
            } catch (_: CancellationException) {
                // Normal pause / seek / stop
            } finally {
                output.stopAndRelease()
                synchronized(lock) {
                    if (activeOutput === output) {
                        activeOutput = null
                    }
                }
                if (completedNaturally) {
                    synchronized(lock) {
                        currentByteOffset = 0
                    }
                    _state.value = _state.value.copy(
                        isPlaying = false,
                        positionMs = 0L,
                    )
                    onDone?.invoke(runId)
                }
            }
        }
        playJob = job
        return job
    }

    private fun alignEven(value: Int): Int = value and 1.inv()

    private fun bytesToMs(bytes: Int, sampleRate: Int): Long {
        val samples = bytes / 2L
        return (samples * 1_000L) / sampleRate.coerceAtLeast(1)
    }

    companion object {
        val SUPPORTED_SPEEDS = listOf(0.75f, 1.0f, 1.25f, 1.5f)
    }
}
