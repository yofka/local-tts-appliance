package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.RemoteIrodoriServerEngine
import io.ktor.http.ContentType
import io.ktor.server.application.call
import io.ktor.server.application.install
import io.ktor.server.cio.CIO
import io.ktor.server.engine.embeddedServer
import io.ktor.server.response.respondText
import io.ktor.server.routing.get
import io.ktor.server.routing.routing
import io.ktor.server.websocket.WebSockets
import io.ktor.server.websocket.webSocket
import io.ktor.websocket.Frame
import io.ktor.websocket.readText
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.ServerSocket
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

class RemoteIrodoriServerEngineTest {

    private fun findFreePort(): Int = ServerSocket(0).use { it.localPort }

    private fun floatArrayToLeBytes(samples: FloatArray): ByteArray {
        val out = ByteArray(samples.size * 4)
        val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) bb.putFloat(s)
        return out
    }

    @Test
    fun urlNormalizationAndFloat32ToPcm16Conversion() {
        assertEquals(
            "ws://192.168.1.50:18889/ws/speak",
            RemoteIrodoriServerEngine.toWebSocketSpeakUrl("http://192.168.1.50:18889/"),
        )
        assertEquals(
            "wss://tts.example.com:443/ws/speak",
            RemoteIrodoriServerEngine.toWebSocketSpeakUrl("https://tts.example.com:443/ws/speak"),
        )
        val fBytes = floatArrayToLeBytes(floatArrayOf(0.0f, 1.0f, -1.0f, 0.5f))
        val pcm16 = RemoteIrodoriServerEngine.float32LeBytesToPcm16Le(fBytes)
        assertEquals(8, pcm16.size)
        val bb = ByteBuffer.wrap(pcm16).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(0.toShort(), bb.short)
        assertEquals(32767.toShort(), bb.short)
        assertEquals((-32767).toShort(), bb.short)
        assertEquals(16384.toShort(), bb.short)
    }

    @Test
    fun streamsFloat32AudioAndFetchesVoicesFromMockWOkadaServer() = runBlocking {
        val port = findFreePort()
        val receivedAuth = AtomicReference<String?>(null)
        val receivedRequest = AtomicReference<String?>(null)

        val mockServer = embeddedServer(CIO, host = "127.0.0.1", port = port) {
            install(WebSockets)
            routing {
                get("/api/v1/voices") {
                    receivedAuth.set(call.request.headers["Authorization"])
                    call.respondText(
                        """{"voices":[{"id":"zundamon","name":"ずんだもん","language":"ja"},{"id":"metan","name":"四国めたん","language":"ja"}]}""",
                        ContentType.Application.Json,
                    )
                }
                webSocket("/ws/speak") {
                    val reqFrame = incoming.receive() as Frame.Text
                    receivedRequest.set(reqFrame.readText())
                    send(Frame.Text("""{"type":"accepted","sample_rate":48000}"""))
                    send(Frame.Text("""{"type":"segment","index":0}"""))
                    val pcmFloat = FloatArray(480) { i -> kotlin.math.sin(i * 0.05).toFloat() * 0.5f }
                    send(Frame.Binary(true, floatArrayToLeBytes(pcmFloat)))
                    send(Frame.Binary(true, floatArrayToLeBytes(pcmFloat)))
                    send(Frame.Text("""{"type":"done","stats":{"first_audio_ms":42.5,"total_ms":110.2}}"""))
                }
            }
        }.start(wait = false)

        try {
            val engine = RemoteIrodoriServerEngine()
            engine.initialize(
                modelDir = null,
                config = EngineRuntimeConfig(
                    remoteIrodoriBaseUrl = "http://127.0.0.1:$port",
                    remoteIrodoriToken = "secret-tok",
                    remoteIrodoriSpeed = 1.1f,
                ),
            )

            assertTrue(engine.isReady)
            assertEquals("Bearer secret-tok", receivedAuth.get())
            assertEquals(2, engine.availableRemoteVoices().size)
            assertEquals("zundamon", engine.availableRemoteVoices()[0].id)

            val cancelFlag = AtomicBoolean(false)
            val chunks = engine.synthesizeStream(
                request = EngineSynthesisRequest(
                    uttId = "rem-1",
                    segIndex = 0,
                    text = "リモートサーバーからのテストです。",
                    voiceId = "zundamon",
                    styleInstruct = "元気に話す",
                ),
                cancelFlag = cancelFlag,
            ).toList()

            assertEquals(false, cancelFlag.get())
            // 2 PCM chunks + 1 terminal isLast chunk
            assertEquals(3, chunks.size)
            assertEquals(48_000, chunks[0].sampleRate)
            assertEquals(480 * 2, chunks[0].pcmBytes.size)
            assertTrue(chunks.last().isLast)
            val sentJson = receivedRequest.get().orEmpty()
            assertTrue(sentJson.contains("zundamon"))
            assertTrue(sentJson.contains("style_caption"))
            assertTrue(engine.runtimeDiagnostics.contains("srv1st=43ms"))
            engine.release()
        } finally {
            mockServer.stop(100, 300)
        }
    }
}
