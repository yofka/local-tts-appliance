package com.wearai.localtts.server.net

import com.wearai.localtts.protocol.CancelRequest
import com.wearai.localtts.protocol.CancelledAck
import com.wearai.localtts.protocol.ClientMessage
import com.wearai.localtts.protocol.ErrorMessage
import com.wearai.localtts.protocol.HealthResponse
import com.wearai.localtts.protocol.PcmFrameCodec
import com.wearai.localtts.protocol.PingMessage
import com.wearai.localtts.protocol.PongMessage
import com.wearai.localtts.protocol.ServerHello
import com.wearai.localtts.protocol.ServerMessage
import com.wearai.localtts.protocol.SynthesisMetrics
import com.wearai.localtts.protocol.SynthesizeRequest
import com.wearai.localtts.protocol.TtsJson
import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.protocol.VoiceInfo
import com.wearai.localtts.protocol.VoicesResponse
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriStageProfile
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.LanguageRoutingTtsEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.Qwen3TtsMnnEngine
import com.wearai.localtts.server.engine.RemoteIrodoriServerEngine
import com.wearai.localtts.server.engine.TtsEngine
import com.wearai.localtts.server.service.DiagnosticsResourceSnapshot
import com.wearai.localtts.server.service.ResourceSample
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.serialization.Serializable
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.application.Application
import io.ktor.server.application.call
import io.ktor.server.application.install
import io.ktor.server.cio.CIO
import io.ktor.server.cio.CIOApplicationEngine
import io.ktor.server.engine.embeddedServer
import io.ktor.server.plugins.contentnegotiation.ContentNegotiation
import io.ktor.server.response.respond
import io.ktor.server.response.respondText
import io.ktor.server.routing.get
import io.ktor.server.routing.routing
import io.ktor.server.websocket.WebSockets
import io.ktor.server.websocket.pingPeriod
import io.ktor.server.websocket.timeout
import io.ktor.server.websocket.webSocket
import io.ktor.websocket.Frame
import io.ktor.websocket.WebSocketSession
import io.ktor.websocket.readText
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.encodeToString
import java.net.BindException
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.time.Duration
import java.util.concurrent.atomic.AtomicInteger

data class DeviceTelemetrySnapshot(
    val thermalState: String = "NONE",
    val memoryPssMb: Int = 0,
    val localAddresses: List<String> = emptyList(),
    val resourceSample: ResourceSample? = null,
)

@Serializable
data class DiagnosticsResponse(
    val status: String,
    val activeEngine: String,
    val activeVoiceId: String,
    val sampleRate: Int,
    val thermalState: String,
    val memoryPssMb: Int,
    val launchParamsTag: String = "",
    val runtimeDiagnostics: String = "",
    val irodoriStageProfile: IrodoriStageProfile? = null,
    val effectiveBackend: String = "",
    val resource: DiagnosticsResourceSnapshot? = null,
)

/**
 * Ktor CIO embedded WebSocket + REST server running on Terminal B (Galaxy S26 Ultra B).
 * Transport-agnostic TCP/IP design works identically over USB tethering (RNDIS/NCM) and Wi-Fi.
 */
class TtsWebSocketServer(
    private val host: String = "0.0.0.0",
    private val port: Int = TtsProtocolConstants.DEFAULT_PORT,
    private val engineProvider: () -> TtsEngine,
    private val voiceStore: VoiceProfileStore,
    private val telemetryProvider: () -> DeviceTelemetrySnapshot = { DeviceTelemetrySnapshot() },
    private val voicesProvider: () -> List<VoiceInfo> = { voiceStore.listVoiceInfos() },
    private val activeVoiceIdProvider: () -> String = { voiceStore.activeVoiceId },
    private val launchParamsTagProvider: () -> String = { "" },
    private val inferenceMutex: Mutex = Mutex(),
    private val onSynthesisStateChanged: (active: Boolean, engineId: String, uttId: String) -> Unit = { _, _, _ -> },
    private val diagnosticsResourceProvider: () -> DiagnosticsResourceSnapshot? = { null },
    private val manualHtmlProvider: () -> String? = { null },
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val activeConnections = AtomicInteger(0)

    private val _lastMetrics = MutableStateFlow<SynthesisMetrics?>(null)
    val lastMetrics: StateFlow<SynthesisMetrics?> = _lastMetrics.asStateFlow()

    private val _connectionCount = MutableStateFlow(0)
    val connectionCount: StateFlow<Int> = _connectionCount.asStateFlow()

    private val scheduler = SynthesisScheduler(
        scope = scope,
        engineProvider = engineProvider,
        onMetricsRecorded = { _lastMetrics.value = it },
        inferenceMutex = inferenceMutex,
        onSynthesisStateChanged = onSynthesisStateChanged,
    )

    private var server: CIOApplicationEngine? = null

    fun start(wait: Boolean = false) {
        if (server != null) return
        if (port > 0) {
            waitUntilPortAvailable(port)
        }
        val instance = embeddedServer(CIO, host = host, port = port) {
            configureTtsRoutes()
        }
        server = instance
        instance.start(wait = wait)
    }

    private fun waitUntilPortAvailable(targetPort: Int, maxAttempts: Int = 12, intervalMs: Long = 100L) {
        var lastError: Throwable? = null
        repeat(maxAttempts) { attempt ->
            try {
                ServerSocket().use { probe ->
                    probe.reuseAddress = true
                    probe.bind(InetSocketAddress(host, targetPort))
                }
                return
            } catch (t: Throwable) {
                lastError = t
                if (attempt < maxAttempts - 1) {
                    runCatching { Thread.sleep(intervalMs) }
                }
            }
        }
        throw BindException("ポート $targetPort が使用中です (${lastError?.message ?: "Address already in use"})")
    }

    fun stop(gracePeriodMillis: Long = 500L, timeoutMillis: Long = 1500L) {
        runCatching { scheduler.close() }
        runCatching { server?.stop(gracePeriodMillis, timeoutMillis) }
        server = null
        scope.cancel()
    }

    fun actualPort(): Int {
        // Ktor CIO supports ephemeral port 0 in tests; fall back to configured port
        return port
    }

    internal fun Application.configureTtsRoutes() {
        install(ContentNegotiation) {
            json(TtsJson)
        }
        install(WebSockets) {
            pingPeriod = Duration.ofSeconds(15)
            timeout = Duration.ofSeconds(30)
            maxFrameSize = 16L * 1024L * 1024L
            masking = false
        }

        routing {
            get(TtsProtocolConstants.HEALTH_PATH) {
                val engine = engineProvider()
                val snap = telemetryProvider()
                call.respond(
                    HealthResponse(
                        status = if (engine.isReady) "ok" else "initializing",
                        activeEngine = engine.id,
                        activeVoiceId = activeVoiceIdProvider(),
                        sampleRate = engine.capabilities.nativeSampleRate,
                        thermalState = snap.thermalState,
                        memoryPssMb = snap.memoryPssMb,
                        activeConnections = activeConnections.get(),
                        localAddresses = snap.localAddresses,
                    ),
                )
            }

            get(TtsProtocolConstants.VOICES_PATH) {
                call.respond(
                    VoicesResponse(
                        activeVoiceId = activeVoiceIdProvider(),
                        voices = voicesProvider(),
                    ),
                )
            }

            get("/docs/multilingual-routing") {
                val html = manualHtmlProvider()
                if (html != null) {
                    call.respondText(html, contentType = ContentType.Text.Html)
                } else {
                    call.respond(HttpStatusCode.NotFound, "Manual HTML is not bundled in this runtime.")
                }
            }

            get("/v1/diagnostics") {
                val engine = engineProvider()
                val snap = telemetryProvider()
                val diag = when (engine) {
                    is LanguageRoutingTtsEngine -> engine.runtimeDiagnostics
                    is IrodoriTtsOnnxEngine -> engine.runtimeDiagnostics
                    is IrodoriCpuNativeEngine -> engine.runtimeDiagnostics
                    is RemoteIrodoriServerEngine -> engine.runtimeDiagnostics
                    is GoogleTtsSeedVcEngine -> engine.runtimeDiagnostics
                    is PhononTtsEngine -> engine.runtimeDiagnostics
                    is NeuTtsMiniEngine -> engine.runtimeDiagnostics
                    is Lfm3AudioGgufEngine -> engine.runtimeDiagnostics
                    is ChibiTtsEngine -> engine.runtimeDiagnostics
                    is Qwen3TtsMnnEngine -> engine.runtimeDiagnostics
                    else -> ""
                }
                val profile = when (engine) {
                    is LanguageRoutingTtsEngine ->
                        (engine.currentJaEngine as? IrodoriTtsOnnxEngine)?.lastStageProfile
                            ?: (engine.currentJaEngine as? IrodoriCpuNativeEngine)?.lastStageProfile
                    is IrodoriTtsOnnxEngine -> engine.lastStageProfile
                    is IrodoriCpuNativeEngine -> engine.lastStageProfile
                    else -> null
                }
                val resourceDiag = diagnosticsResourceProvider()
                call.respond(
                    DiagnosticsResponse(
                        status = if (engine.isReady) "ok" else "initializing",
                        activeEngine = engine.id,
                        activeVoiceId = activeVoiceIdProvider(),
                        sampleRate = engine.capabilities.nativeSampleRate,
                        thermalState = snap.thermalState,
                        memoryPssMb = snap.memoryPssMb,
                        launchParamsTag = launchParamsTagProvider(),
                        runtimeDiagnostics = diag,
                        irodoriStageProfile = profile,
                        effectiveBackend = resourceDiag?.effectiveBackend?.displayLabel.orEmpty(),
                        resource = resourceDiag,
                    ),
                )
            }

            webSocket(TtsProtocolConstants.WS_STREAM_PATH) {
                val sendMutex = Mutex()
                _connectionCount.value = activeConnections.incrementAndGet()

                suspend fun sendServerMessage(msg: ServerMessage) {
                    val payload = TtsJson.encodeToString<ServerMessage>(msg)
                    sendMutex.withLock {
                        send(Frame.Text(payload))
                    }
                }

                suspend fun sendBinaryFrame(bytes: ByteArray) {
                    sendMutex.withLock {
                        send(Frame.Binary(fin = true, data = bytes))
                    }
                }

                try {
                    val engine = engineProvider()
                    val snap = telemetryProvider()
                    sendServerMessage(
                        ServerHello(
                            activeEngine = engine.id,
                            availableVoices = voicesProvider(),
                            sampleRate = engine.capabilities.nativeSampleRate,
                            thermalState = snap.thermalState,
                        ),
                    )

                    for (frame in incoming) {
                        if (frame !is Frame.Text) continue
                        val raw = frame.readText()
                        val msg = try {
                            TtsJson.decodeFromString<ClientMessage>(raw)
                        } catch (e: Exception) {
                            sendServerMessage(
                                ErrorMessage(
                                    code = "INVALID_JSON",
                                    message = e.message ?: "Malformed client message",
                                    recoverable = true,
                                ),
                            )
                            continue
                        }

                        when (msg) {
                            is PingMessage -> {
                                sendServerMessage(
                                    PongMessage(
                                        clientTimestampMs = msg.clientTimestampMs,
                                        serverTimestampMs = System.currentTimeMillis(),
                                    ),
                                )
                            }

                            is CancelRequest -> {
                                val abortedRunning = scheduler.cancelUtterance(msg.uttId)
                                if (!abortedRunning) {
                                    // Emit ack immediately if utterance was already idle or only queued
                                    sendServerMessage(CancelledAck(uttId = msg.uttId))
                                }
                            }

                            is SynthesizeRequest -> {
                                if (msg.text.isBlank()) {
                                    sendServerMessage(
                                        ErrorMessage(
                                            uttId = msg.uttId,
                                            code = "EMPTY_TEXT",
                                            message = "text must not be blank",
                                        ),
                                    )
                                    continue
                                }
                                scheduler.enqueue(
                                    ScheduledTask(
                                        request = msg,
                                        onSegmentStart = { start -> sendServerMessage(start) },
                                        onPcmFrame = { pcm -> sendBinaryFrame(PcmFrameCodec.encode(pcm)) },
                                        onSegmentEnd = { end -> sendServerMessage(end) },
                                        onCancelled = { uId, seg ->
                                            sendServerMessage(CancelledAck(uttId = uId, segIndex = seg))
                                        },
                                        onError = { uId, code, errMsg ->
                                            sendServerMessage(
                                                ErrorMessage(
                                                    uttId = uId,
                                                    code = code,
                                                    message = errMsg,
                                                    recoverable = true,
                                                ),
                                            )
                                        },
                                    ),
                                )
                            }
                        }
                    }
                } finally {
                    _connectionCount.value = activeConnections.decrementAndGet()
                }
            }
        }
    }
}
