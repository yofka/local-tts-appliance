package com.wearai.localtts.client

import com.wearai.localtts.client.audio.PcmAudioSink
import com.wearai.localtts.protocol.CancelRequest
import com.wearai.localtts.protocol.CancelledAck
import com.wearai.localtts.protocol.ClientMessage
import com.wearai.localtts.protocol.PcmAudioFrame
import com.wearai.localtts.protocol.PcmFrameCodec
import com.wearai.localtts.protocol.PcmFrameFlags
import com.wearai.localtts.protocol.SegmentEnd
import com.wearai.localtts.protocol.SegmentStart
import com.wearai.localtts.protocol.ServerHello
import com.wearai.localtts.protocol.ServerMessage
import com.wearai.localtts.protocol.SynthesisMetrics
import com.wearai.localtts.protocol.SynthesizeRequest
import com.wearai.localtts.protocol.TtsJson
import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.protocol.VoiceInfo
import io.ktor.server.application.install
import io.ktor.server.cio.CIO
import io.ktor.server.engine.ApplicationEngine
import io.ktor.server.engine.embeddedServer
import io.ktor.server.routing.routing
import io.ktor.server.websocket.WebSockets
import io.ktor.server.websocket.webSocket
import io.ktor.websocket.Frame
import io.ktor.websocket.readText
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.encodeToString
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.net.ServerSocket
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

private class RecordingAudioSink : PcmAudioSink {
    val totalBytes = AtomicInteger(0)
    val interruptCount = AtomicInteger(0)
    val completeCount = AtomicInteger(0)
    @Volatile var lastSampleRate: Int = 0

    override fun onStreamStart(sampleRate: Int) {
        lastSampleRate = sampleRate
    }

    override fun writePcm(pcmBytes: ByteArray) {
        totalBytes.addAndGet(pcmBytes.size)
    }

    override fun onStreamComplete() {
        completeCount.incrementAndGet()
    }

    override fun interrupt() {
        interruptCount.incrementAndGet()
    }

    override fun release() = Unit
}

class LocalTtsClientE2ETest {

    private var port: Int = 0
    private var server: ApplicationEngine? = null
    private val cancelledUttIds = ConcurrentHashMap.newKeySet<String>()

    @Before
    fun setUp() {
        cancelledUttIds.clear()
        port = ServerSocket(0).use { it.localPort }
        server = embeddedServer(CIO, host = "127.0.0.1", port = port) {
            install(WebSockets)
            routing {
                webSocket(TtsProtocolConstants.WS_STREAM_PATH) {
                    val hello: ServerMessage = ServerHello(
                        activeEngine = "mock-pcm-test",
                        availableVoices = listOf(VoiceInfo("default", "Test Voice")),
                        sampleRate = 24_000,
                    )
                    send(Frame.Text(TtsJson.encodeToString(hello)))

                    for (frame in incoming) {
                        if (frame !is Frame.Text) continue
                        when (val msg = TtsJson.decodeFromString<ClientMessage>(frame.readText())) {
                            is CancelRequest -> {
                                cancelledUttIds.add(msg.uttId)
                                val ack: ServerMessage = CancelledAck(uttId = msg.uttId)
                                send(Frame.Text(TtsJson.encodeToString(ack)))
                            }
                            is SynthesizeRequest -> {
                                launch {
                                    val uttHash = PcmFrameCodec.stableUtteranceHash(msg.uttId)
                                    val start: ServerMessage = SegmentStart(
                                        uttId = msg.uttId,
                                        uttHash = uttHash,
                                        segIndex = msg.segIndex,
                                        sampleRate = 24_000,
                                    )
                                    send(Frame.Text(TtsJson.encodeToString(start)))

                                    val chunks = if (msg.text.length > 25) 20 else 3
                                    for (i in 0 until chunks) {
                                        if (cancelledUttIds.contains(msg.uttId)) return@launch
                                        val flags = when (i) {
                                            0 -> PcmFrameFlags.FIRST_CHUNK
                                            chunks - 1 -> PcmFrameFlags.LAST_CHUNK
                                            else -> PcmFrameFlags.NONE
                                        }
                                        val pcm = ByteArray(1920) { 0x10 } // 40ms @ 24kHz
                                        val encoded = PcmFrameCodec.encode(
                                            PcmAudioFrame(uttHash, msg.segIndex, i, 24_000, flags, pcm),
                                        )
                                        send(Frame.Binary(true, encoded))
                                        delay(25)
                                    }
                                    if (!cancelledUttIds.contains(msg.uttId)) {
                                        val end: ServerMessage = SegmentEnd(
                                            uttId = msg.uttId,
                                            segIndex = msg.segIndex,
                                            metrics = SynthesisMetrics(
                                                totalAudioMs = chunks * 40L,
                                                ttfaMs = 25L,
                                                totalGenMs = chunks * 25L,
                                                rtf = 0.6,
                                                chunkCount = chunks,
                                            ),
                                        )
                                        send(Frame.Text(TtsJson.encodeToString(end)))
                                    }
                                }
                            }
                            else -> Unit
                        }
                    }
                }
            }
        }.start(wait = false)
        Thread.sleep(300)
    }

    @After
    fun tearDown() {
        server?.stop(200, 500)
    }

    @Test
    fun streamingSpeechDeliversPcmAndCompletes() = runBlocking {
        val sink = RecordingAudioSink()
        val client = LocalTtsClient(audioSink = sink)

        val hello = client.connect("ws://127.0.0.1:$port${TtsProtocolConstants.WS_STREAM_PATH}")
        assertEquals("mock-pcm-test", hello.activeEngine)
        assertEquals(ConnectionState.CONNECTED, client.connectionState.value)

        val tokens = flow {
            emit("了解しました。")
            delay(10)
            emit("次の案内を始めます。")
        }
        client.speakStreaming(tokens, uttId = "e2e-utt-1", language = "ja")

        assertEquals(24_000, sink.lastSampleRate)
        assertEquals(2 * 3 * 1920, sink.totalBytes.get())
        assertEquals(1, sink.completeCount.get())
        client.close()
    }

    @Test
    fun bargeInCancelInterruptsSinkAndStopsStream() = runBlocking {
        val sink = RecordingAudioSink()
        val client = LocalTtsClient(audioSink = sink)
        client.connect("ws://127.0.0.1:$port${TtsProtocolConstants.WS_STREAM_PATH}")

        val speakJob = async {
            client.speakText(
                text = "これは非常に長い発話で、バージインの割り込みテストを行っています。",
                uttId = "e2e-cancel-1",
                language = "ja",
            )
        }

        // Wait until first chunk arrives
        val deadline = System.currentTimeMillis() + 2_000L
        while (sink.totalBytes.get() == 0 && System.currentTimeMillis() < deadline) {
            delay(10)
        }
        assertTrue("Expected initial audio chunk before cancel", sink.totalBytes.get() > 0)

        val acked = client.cancelCurrentSpeech("vad_barge_in")
        assertTrue("Expected CancelledAck from server", acked)
        assertTrue("AudioSink should be interrupted immediately", sink.interruptCount.get() >= 1)

        speakJob.await()
        assertTrue("Total bytes should stop well below full 20-chunk stream", sink.totalBytes.get() < 20 * 1920)
        client.close()
    }
}
