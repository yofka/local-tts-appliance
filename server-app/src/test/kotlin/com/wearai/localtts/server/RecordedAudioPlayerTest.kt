package com.wearai.localtts.server

import com.wearai.localtts.server.client.RecordedAudioPlayer
import com.wearai.localtts.server.client.ReplayAudioOutput
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class RecordedAudioPlayerTest {

    private class FakeReplayOutput : ReplayAudioOutput {
        val writtenBytes = AtomicInteger(0)
        val lastSpeed = AtomicReference(1.0f)
        val startedSampleRate = AtomicInteger(0)

        override fun start(sampleRate: Int, speed: Float) {
            startedSampleRate.set(sampleRate)
            lastSpeed.set(speed)
        }

        override fun setSpeed(speed: Float) {
            lastSpeed.set(speed)
        }

        override fun write(pcmChunk: ByteArray, offset: Int, length: Int) {
            writtenBytes.addAndGet(length)
        }

        override fun stopAndRelease() = Unit
    }

    @Test
    fun playsFromSeekFractionAppliesSpeedAndFiresCompletionCallback() = runBlocking {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val fakeOutput = FakeReplayOutput()
        val player = RecordedAudioPlayer(scope = scope, outputFactory = { fakeOutput })

        try {
            val pcm = ByteArray(24_000 * 2) // 1.0s at 24kHz mono 16-bit
            var completedId = -1L

            player.setSpeed(1.5f)
            player.setContinuousPlay(true)
            val job = player.play(
                runId = 42L,
                pcm = pcm,
                sampleRate = 24_000,
                startFraction = 0.5f,
                onCompleted = { completedId = it },
            )
            job?.join()

            assertEquals(24_000, fakeOutput.startedSampleRate.get())
            assertEquals(1.5f, fakeOutput.lastSpeed.get(), 0.001f)
            assertEquals("Starting at 0.5 fraction should play second half", pcm.size / 2, fakeOutput.writtenBytes.get())
            assertEquals(42L, completedId)
            assertFalse(player.state.value.isPlaying)
            assertTrue(player.state.value.continuousPlay)
        } finally {
            player.stop()
            scope.cancel()
        }
    }
}
