package com.wearai.localtts.server

import com.wearai.localtts.client.audio.PcmAudioSink
import com.wearai.localtts.server.client.LoopbackTtsTester
import com.wearai.localtts.server.client.PlaybackDeliveryMode
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.net.TtsWebSocketServer
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.ServerSocket

class LoopbackTtsTesterTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakePlaybackSink(
        private val onPlaybackStarted: () -> Unit,
    ) : PcmAudioSink {
        private var started = false
        var totalBytes = 0
            private set

        override fun onStreamStart(sampleRate: Int) = Unit

        override fun writePcm(pcmBytes: ByteArray) {
            totalBytes += pcmBytes.size
            if (!started && totalBytes >= 2400) {
                started = true
                onPlaybackStarted()
            }
        }

        override fun onStreamComplete() {
            if (!started && totalBytes > 0) {
                started = true
                onPlaybackStarted()
            }
        }

        override fun interrupt() {
            started = false
            totalBytes = 0
        }

        override fun release() {
            interrupt()
        }
    }

    private fun findFreePort(): Int = ServerSocket(0).use { it.localPort }

    @Test
    fun measuresPlaybackStartAndGenerationCompleteOverRealLoopbackWebSocket() = runBlocking {
        val port = findFreePort()
        val engine = MockPcmTtsEngine().apply { initialize(null, EngineRuntimeConfig()) }
        val voiceStore = VoiceProfileStore(tempFolder.newFolder("voices"))
        val server = TtsWebSocketServer(
            host = "127.0.0.1",
            port = port,
            engineProvider = { engine },
            voiceStore = voiceStore,
        )
        server.start(wait = false)

        var replayOutputsCreated = 0
        var replayedBytes = 0
        val tester = LoopbackTtsTester(
            audioSinkFactory = { onStart -> FakePlaybackSink(onStart) },
            replayOutputFactory = {
                replayOutputsCreated++
                object : com.wearai.localtts.server.client.ReplayAudioOutput {
                    override fun start(sampleRate: Int, speed: Float) = Unit
                    override fun setSpeed(speed: Float) = Unit
                    override fun write(pcmChunk: ByteArray, offset: Int, length: Int) {
                        replayedBytes += length
                    }
                    override fun stopAndRelease() = Unit
                }
            },
            maxHistory = 3,
        )
        try {
            val wsUrl = LoopbackTtsTester.defaultLoopbackUrl(port)
            val rec1 = tester.generateAndPlay(
                wsUrl = wsUrl,
                text = "あ、わかりました。確認しますね。",
                language = "ja",
                modeHint = "QNN_HTP",
            )

            assertNull(rec1.error)
            assertFalse(rec1.cancelled)
            assertTrue(rec1.engineLabel.contains("mock-pcm"))
            assertNotNull(rec1.firstAudioRxMs)
            assertNotNull(rec1.playbackStartMs)
            assertTrue("generationCompleteMs should be >= playbackStartMs", rec1.generationCompleteMs >= rec1.playbackStartMs!!)
            assertTrue("playbackStartMs should be >= firstAudioRxMs", rec1.playbackStartMs!! >= rec1.firstAudioRxMs!!)
            assertTrue("totalAudioMs should be positive", rec1.totalAudioMs > 0L)
            assertTrue("recorded PCM should be retained for replay", rec1.hasAudio)
            assertTrue("recorded PCM size should be positive", rec1.recordedPcm!!.isNotEmpty())
            assertTrue("waveformPeaks should be extracted", rec1.waveformPeaks.isNotEmpty())

            // Verify replaying a recorded run feeds the exact PCM bytes to RecordedAudioPlayer
            assertTrue("replayRun should succeed for recorded run", tester.replayRun(rec1.runId))
            assertEquals(1, replayOutputsCreated)
            assertEquals(rec1.recordedPcm!!.size, replayedBytes)
            assertNull("playingRunId should clear after replay finishes", tester.state.value.playingRunId)

            // Verify favorite / rating / memo annotations
            tester.toggleFavorite(rec1.runId)
            tester.setQualityRating(rec1.runId, com.wearai.localtts.server.client.QualityRating.GOOD)
            tester.updateMemo(rec1.runId, "クリアな発音")
            val annotated = tester.state.value.history.first { it.runId == rec1.runId }
            assertTrue(annotated.isFavorite)
            assertEquals(com.wearai.localtts.server.client.QualityRating.GOOD, annotated.qualityRating)
            assertEquals("クリアな発音", annotated.memo)
            // Unstar so the maxHistory=3 eviction test below behaves deterministically
            tester.toggleFavorite(rec1.runId)

            val trace = rec1.timeline
            assertNotNull("timeline trace should be recorded for completed run", trace)
            val stagesPresent = trace!!.spans.map { it.stage }.toSet()
            assertEquals(
                "all 5 pipeline stages should be recorded",
                com.wearai.localtts.server.client.TimelineStage.entries.toSet(),
                stagesPresent,
            )
            assertTrue("rows should include Prefill + at least 1 chunk", trace.rows.size >= 2)
            val reqPt = trace.findPoint(com.wearai.localtts.server.client.TimelineTraceBuilder.POINT_REQ_SENT)
            val playPt = trace.findPoint(com.wearai.localtts.server.client.TimelineTraceBuilder.POINT_PLAYBACK_START)
            val genEndPt = trace.findPoint(com.wearai.localtts.server.client.TimelineTraceBuilder.POINT_GEN_COMPLETE)
            assertNotNull(reqPt)
            assertNotNull(playPt)
            assertNotNull(genEndPt)
            assertEquals(rec1.generationCompleteMs, trace.deltaMs(reqPt!!, genEndPt!!))
            assertTrue(trace.deltaMs(reqPt, playPt!!) >= 0L)

            // Also verify BATCH mode buffers until generation completes before starting playback
            val recBatch = tester.generateAndPlay(
                wsUrl = wsUrl,
                text = "バッチ再生モードのテストです。",
                language = "ja",
                deliveryMode = PlaybackDeliveryMode.BATCH,
            )
            assertNull(recBatch.error)
            assertEquals(PlaybackDeliveryMode.BATCH, recBatch.deliveryMode)
            assertNotNull(recBatch.playbackStartMs)
            assertNotNull(recBatch.timeline)
            assertTrue(recBatch.totalAudioMs > 0L)

            // Run 2 more times to verify history cap (maxHistory = 3) and newest-first order
            repeat(2) { idx ->
                val r = tester.generateAndPlay(wsUrl = wsUrl, text = "テスト発話 $idx", language = "ja")
                assertNull(r.error)
            }
            val history = tester.state.value.history
            assertEquals(3, history.size)
            assertEquals(4L, history[0].runId)
            assertEquals(3L, history[1].runId)
            assertEquals(2L, history[2].runId)

            tester.clearHistory()
            assertTrue(tester.state.value.history.isEmpty())
            assertNull(tester.state.value.latestRun)
        } finally {
            tester.release()
            server.stop()
            engine.release()
        }
    }
}
