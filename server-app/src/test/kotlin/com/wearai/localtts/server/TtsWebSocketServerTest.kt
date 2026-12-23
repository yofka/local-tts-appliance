package com.wearai.localtts.server

import com.wearai.localtts.protocol.CancelRequest
import com.wearai.localtts.protocol.CancelledAck
import com.wearai.localtts.protocol.ClientMessage
import com.wearai.localtts.protocol.HealthResponse
import com.wearai.localtts.protocol.PcmAudioFrame
import com.wearai.localtts.protocol.PcmFrameCodec
import com.wearai.localtts.protocol.SegmentEnd
import com.wearai.localtts.protocol.SegmentStart
import com.wearai.localtts.protocol.ServerHello
import com.wearai.localtts.protocol.ServerMessage
import com.wearai.localtts.protocol.SynthesizeRequest
import com.wearai.localtts.protocol.TtsJson
import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.net.DiagnosticsResponse
import com.wearai.localtts.server.net.TtsWebSocketServer
import com.wearai.localtts.server.service.AcceleratorKind
import com.wearai.localtts.server.service.DiagnosticsResourceSnapshot
import com.wearai.localtts.server.service.EffectiveBackendInfo
import com.wearai.localtts.server.service.ResourceSample
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.encodeToString
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.net.ServerSocket
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class TtsWebSocketServerTest {

    private lateinit var tempDir: File
    private lateinit var engine: MockPcmTtsEngine
    private lateinit var server: TtsWebSocketServer
    private var port: Int = 0
    private val httpClient = OkHttpClient()
    private val synthesisEvents = CopyOnWriteArrayList<Pair<Boolean, String>>()

    @Before
    fun setUp() {
        runBlocking {
            tempDir = Files.createTempDirectory("tts-server-test").toFile()
            port = ServerSocket(0).use { it.localPort }
            engine = MockPcmTtsEngine(simulatedTtfaMs = 15L, chunkDurationMs = 80, chunkComputeDelayMs = 15L)
            engine.initialize(null, EngineRuntimeConfig())
            synthesisEvents.clear()
            server = TtsWebSocketServer(
                host = "127.0.0.1",
                port = port,
                engineProvider = { engine },
                voiceStore = VoiceProfileStore(tempDir),
                onSynthesisStateChanged = { active, _, uttId ->
                    synthesisEvents.add(active to uttId)
                },
                diagnosticsResourceProvider = {
                    DiagnosticsResourceSnapshot(
                        lifecyclePhase = "SERVER_RUNNING",
                        isSynthesizing = false,
                        effectiveBackend = EffectiveBackendInfo(
                            actualAccelerator = AcceleratorKind.MOCK,
                            shortBadge = "MOCK",
                            displayLabel = "テスト音源 (CPU軽量)",
                        ),
                        baselinePssMb = 100,
                        modelLoadDeltaMb = 20,
                        current = ResourceSample(timestampMs = 1_000L, appCpuPercent = 12f, memoryPssMb = 120),
                    )
                },
            )
            server.start(wait = false)
            // Brief readiness poll on /health
            val deadline = System.currentTimeMillis() + 5_000L
            while (System.currentTimeMillis() < deadline) {
                try {
                    httpClient.newCall(
                        Request.Builder().url("http://127.0.0.1:$port${TtsProtocolConstants.HEALTH_PATH}").build(),
                    ).execute().use { resp ->
                        if (resp.isSuccessful) return@runBlocking
                    }
                } catch (_: Exception) {
                    Thread.sleep(50)
                }
            }
            throw AssertionError("Server did not start on port $port in time")
        }
    }

    @After
    fun tearDown() {
        runBlocking {
            server.stop()
            engine.release()
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun healthEndpointReportsReadyEngine() {
        val resp = httpClient.newCall(
            Request.Builder().url("http://127.0.0.1:$port${TtsProtocolConstants.HEALTH_PATH}").build(),
        ).execute()
        assertTrue(resp.isSuccessful)
        val body = resp.body!!.string()
        val health = TtsJson.decodeFromString<HealthResponse>(body)
        assertEquals("ok", health.status)
        assertEquals("mock-pcm", health.activeEngine)
        assertEquals(24_000, health.sampleRate)
    }

    @Test
    fun diagnosticsEndpointIncludesResourceSnapshot() {
        val resp = httpClient.newCall(
            Request.Builder().url("http://127.0.0.1:$port/v1/diagnostics").build(),
        ).execute()
        assertTrue(resp.isSuccessful)
        val diag = TtsJson.decodeFromString<DiagnosticsResponse>(resp.body!!.string())
        assertEquals("ok", diag.status)
        assertEquals("テスト音源 (CPU軽量)", diag.effectiveBackend)
        assertNotNull(diag.resource)
        assertEquals(120, diag.resource!!.current.memoryPssMb)
        assertEquals(20, diag.resource!!.modelLoadDeltaMb)
    }

    @Test
    fun websocketStreamsPcmChunksInOrderAndCompletes() {
        val helloLatch = CountDownLatch(1)
        val endLatch = CountDownLatch(1)
        val receivedFrames = CopyOnWriteArrayList<PcmAudioFrame>()
        var segmentStart: SegmentStart? = null
        var segmentEnd: SegmentEnd? = null

        val req = Request.Builder()
            .url("ws://127.0.0.1:$port${TtsProtocolConstants.WS_STREAM_PATH}")
            .build()

        val ws = httpClient.newWebSocket(
            req,
            object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    when (val msg = TtsJson.decodeFromString<ServerMessage>(text)) {
                        is ServerHello -> helloLatch.countDown()
                        is SegmentStart -> segmentStart = msg
                        is SegmentEnd -> {
                            segmentEnd = msg
                            endLatch.countDown()
                        }
                        else -> Unit
                    }
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    receivedFrames.add(PcmFrameCodec.decode(bytes.toByteArray()))
                }
            },
        )

        assertTrue("Expected ServerHello", helloLatch.await(3, TimeUnit.SECONDS))

        val synth: ClientMessage = SynthesizeRequest(
            uttId = "utt-stream-1",
            segIndex = 0,
            text = "こんにちは、ローカル音声合成テストです。",
            language = "ja",
        )
        ws.send(TtsJson.encodeToString(synth))

        assertTrue("Expected SegmentEnd", endLatch.await(5, TimeUnit.SECONDS))
        assertNotNull(segmentStart)
        assertNotNull(segmentEnd)
        assertTrue("Expected multiple PCM frames", receivedFrames.size >= 4)
        assertTrue(receivedFrames.first().isFirstChunk)
        assertTrue(receivedFrames.last().isLastChunk)
        assertEquals(receivedFrames.indices.toList(), receivedFrames.map { it.seqNo })
        assertTrue("Expected synthesis active=true callback", synthesisEvents.any { it.first && it.second == "utt-stream-1" })
        assertTrue("Expected synthesis active=false callback", synthesisEvents.any { !it.first && it.second == "utt-stream-1" })
        ws.close(1000, "done")
    }

    @Test
    fun bargeInCancelAbortsRunningSynthesisPromptly() {
        val helloLatch = CountDownLatch(1)
        val firstChunkLatch = CountDownLatch(1)
        val cancelLatch = CountDownLatch(1)
        val receivedFrames = CopyOnWriteArrayList<PcmAudioFrame>()
        var cancelledAck: CancelledAck? = null

        val ws = httpClient.newWebSocket(
            Request.Builder().url("ws://127.0.0.1:$port${TtsProtocolConstants.WS_STREAM_PATH}").build(),
            object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    when (val msg = TtsJson.decodeFromString<ServerMessage>(text)) {
                        is ServerHello -> helloLatch.countDown()
                        is CancelledAck -> {
                            cancelledAck = msg
                            cancelLatch.countDown()
                        }
                        else -> Unit
                    }
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    receivedFrames.add(PcmFrameCodec.decode(bytes.toByteArray()))
                    firstChunkLatch.countDown()
                }
            },
        )

        assertTrue(helloLatch.await(3, TimeUnit.SECONDS))

        // Long text (~4 seconds of audio => ~50 chunks)
        val longReq: ClientMessage = SynthesizeRequest(
            uttId = "utt-cancel-1",
            segIndex = 0,
            text = "これは非常に長いテスト発話です。途中でユーザーが割り込んだときに即座に中断されることを確認します。",
            language = "ja",
        )
        ws.send(TtsJson.encodeToString(longReq))

        assertTrue("Expected first PCM chunk", firstChunkLatch.await(3, TimeUnit.SECONDS))
        val cancelReq: ClientMessage = CancelRequest(uttId = "utt-cancel-1", reason = "barge_in")
        ws.send(TtsJson.encodeToString(cancelReq))

        assertTrue("Expected CancelledAck", cancelLatch.await(3, TimeUnit.SECONDS))
        assertEquals("utt-cancel-1", cancelledAck?.uttId)
        assertTrue("Should abort well before all ~50 chunks", receivedFrames.size < 25)
        ws.close(1000, "done")
    }
}
