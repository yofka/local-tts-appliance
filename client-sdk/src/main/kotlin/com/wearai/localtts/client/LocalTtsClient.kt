package com.wearai.localtts.client

import com.wearai.localtts.client.audio.PcmAudioSink
import com.wearai.localtts.client.chunking.ChunkerConfig
import com.wearai.localtts.client.chunking.chunkForTts
import com.wearai.localtts.protocol.CancelRequest
import com.wearai.localtts.protocol.CancelledAck
import com.wearai.localtts.protocol.ClientMessage
import com.wearai.localtts.protocol.ErrorMessage
import com.wearai.localtts.protocol.PcmFrameCodec
import com.wearai.localtts.protocol.PongMessage
import com.wearai.localtts.protocol.SegmentEnd
import com.wearai.localtts.protocol.SegmentStart
import com.wearai.localtts.protocol.ServerHello
import com.wearai.localtts.protocol.ServerMessage
import com.wearai.localtts.protocol.SynthesisMetrics
import com.wearai.localtts.protocol.SynthesizeRequest
import com.wearai.localtts.protocol.TtsJson
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.encodeToString
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap

enum class ConnectionState {
    DISCONNECTED,
    CONNECTING,
    CONNECTED,
    ERROR,
}

data class ClientSegmentMetrics(
    val uttId: String,
    val segIndex: Int,
    val endToEndTtfaMs: Long,
    val serverMetrics: SynthesisMetrics,
)

/**
 * Drop-in client facade for Terminal A (`WearableAgent` / `AiAssistApp`) to stream
 * LLM text clauses to Terminal B (`LocalTtsServer`) over USB-C or Wi-Fi and play
 * Raw PCM16LE audio in real time with instant barge-in cancellation.
 */
class LocalTtsClient(
    private val audioSink: PcmAudioSink,
    private val chunkerConfig: ChunkerConfig = ChunkerConfig(),
    private val scope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.IO),
) {
    private val _connectionState = MutableStateFlow(ConnectionState.DISCONNECTED)
    val connectionState: StateFlow<ConnectionState> = _connectionState.asStateFlow()

    private val _serverHello = MutableStateFlow<ServerHello?>(null)
    val serverHello: StateFlow<ServerHello?> = _serverHello.asStateFlow()

    private val _segmentMetrics = MutableSharedFlow<ClientSegmentMetrics>(extraBufferCapacity = 32)
    val segmentMetrics: SharedFlow<ClientSegmentMetrics> = _segmentMetrics.asSharedFlow()

    private val _errors = MutableSharedFlow<ErrorMessage>(extraBufferCapacity = 16)
    val errors: SharedFlow<ErrorMessage> = _errors.asSharedFlow()

    @Volatile
    private var webSocket: WebSocket? = null

    @Volatile
    private var currentUttId: String? = null

    private val cancelledHashes = ConcurrentHashMap.newKeySet<Int>()
    private val segmentSendTimeNs = ConcurrentHashMap<String, Long>()
    private val segmentFirstAudioMs = ConcurrentHashMap<String, Long>()
    private val segmentCompletions = ConcurrentHashMap<String, CompletableDeferred<Boolean>>()
    private val cancelAcks = ConcurrentHashMap<String, CompletableDeferred<Unit>>()

    /**
     * Connects to Terminal B WebSocket URL using the provided [okHttpClient]
     * (e.g., USB-bound client from `UsbNetworkBinder.buildOkHttpClient()`).
     */
    suspend fun connect(
        wsUrl: String,
        okHttpClient: OkHttpClient = OkHttpClient(),
        timeoutMs: Long = 5_000L,
    ): ServerHello {
        disconnect()
        _connectionState.value = ConnectionState.CONNECTING
        val helloReady = CompletableDeferred<ServerHello>()

        val request = Request.Builder().url(wsUrl).build()
        val ws = okHttpClient.newWebSocket(
            request,
            object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    handleServerText(text, helloReady)
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    handleServerBinary(bytes.toByteArray())
                }

                override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                    _connectionState.value = ConnectionState.ERROR
                    if (!helloReady.isCompleted) {
                        helloReady.completeExceptionally(t)
                    }
                    failAllPending(t)
                }

                override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                    _connectionState.value = ConnectionState.DISCONNECTED
                }
            },
        )
        webSocket = ws

        return withTimeout(timeoutMs) {
            helloReady.await()
        }
    }

    /**
     * Consumes an LLM token stream (e.g. Gemma 4 E2B), chunks into natural clauses,
     * streams them to Terminal B, and plays PCM chunks as they arrive.
     */
    suspend fun speakStreaming(
        tokenFlow: Flow<String>,
        uttId: String = UUID.randomUUID().toString(),
        language: String = "auto",
        voiceId: String = "default",
        styleInstruct: String? = null,
    ) {
        currentUttId = uttId
        val uttHash = PcmFrameCodec.stableUtteranceHash(uttId)
        cancelledHashes.remove(uttHash)

        var segIdx = 0
        val pendingDeferreds = mutableListOf<CompletableDeferred<Boolean>>()

        tokenFlow.chunkForTts(chunkerConfig).collect { clause ->
            if (cancelledHashes.contains(uttHash)) return@collect
            val deferred = sendSynthesizeSegment(
                uttId = uttId,
                segIndex = segIdx++,
                text = clause,
                language = language,
                voiceId = voiceId,
                styleInstruct = styleInstruct,
            )
            pendingDeferreds.add(deferred)
        }

        for (d in pendingDeferreds) {
            if (cancelledHashes.contains(uttHash)) break
            d.await()
        }
        if (!cancelledHashes.contains(uttHash)) {
            audioSink.onStreamComplete()
        }
    }

    suspend fun speakText(
        text: String,
        uttId: String = UUID.randomUUID().toString(),
        language: String = "auto",
        voiceId: String = "default",
        styleInstruct: String? = null,
    ) {
        speakStreaming(
            tokenFlow = kotlinx.coroutines.flow.flowOf(text),
            uttId = uttId,
            language = language,
            voiceId = voiceId,
            styleInstruct = styleInstruct,
        )
    }

    /**
     * Immediate barge-in cancellation:
     * 1) Marks the utterance hash cancelled so any in-flight USB PCM frames are dropped instantly.
     * 2) Calls `audioSink.interrupt()` (<10ms local AudioTrack flush).
     * 3) Sends `CancelRequest` to Terminal B to halt GPU/CPU synthesis immediately.
     */
    suspend fun cancelCurrentSpeech(reason: String = "barge_in", awaitAckMs: Long = 1_500L): Boolean {
        val uttId = currentUttId ?: return false
        val uttHash = PcmFrameCodec.stableUtteranceHash(uttId)
        cancelledHashes.add(uttHash)
        audioSink.interrupt()

        // Unblock any awaiting segment callers locally
        segmentCompletions.entries
            .filter { it.key.startsWith("$uttId:") }
            .forEach { it.value.complete(false) }

        val ack = CompletableDeferred<Unit>()
        cancelAcks[uttId] = ack
        val req: ClientMessage = CancelRequest(uttId = uttId, reason = reason)
        webSocket?.send(TtsJson.encodeToString(req))

        return runCatching {
            withTimeout(awaitAckMs) { ack.await() }
            true
        }.getOrDefault(false)
    }

    fun disconnect() {
        audioSink.interrupt()
        webSocket?.close(1000, "client_disconnect")
        webSocket = null
        _connectionState.value = ConnectionState.DISCONNECTED
    }

    fun close() {
        disconnect()
        audioSink.release()
        scope.cancel()
    }

    private fun sendSynthesizeSegment(
        uttId: String,
        segIndex: Int,
        text: String,
        language: String,
        voiceId: String,
        styleInstruct: String?,
    ): CompletableDeferred<Boolean> {
        val ws = checkNotNull(webSocket) { "LocalTtsClient is not connected" }
        val key = "$uttId:$segIndex"
        val done = CompletableDeferred<Boolean>()
        segmentCompletions[key] = done
        segmentSendTimeNs[key] = System.nanoTime()

        val req: ClientMessage = SynthesizeRequest(
            uttId = uttId,
            segIndex = segIndex,
            text = text,
            language = language,
            voiceId = voiceId,
            styleInstruct = styleInstruct,
        )
        ws.send(TtsJson.encodeToString(req))
        return done
    }

    private fun handleServerText(text: String, helloReady: CompletableDeferred<ServerHello>) {
        val msg = runCatching { TtsJson.decodeFromString<ServerMessage>(text) }.getOrNull() ?: return
        when (msg) {
            is ServerHello -> {
                _serverHello.value = msg
                _connectionState.value = ConnectionState.CONNECTED
                if (!helloReady.isCompleted) helloReady.complete(msg)
            }
            is SegmentStart -> {
                if (!cancelledHashes.contains(msg.uttHash)) {
                    audioSink.onStreamStart(msg.sampleRate)
                }
            }
            is SegmentEnd -> {
                val key = "${msg.uttId}:${msg.segIndex}"
                val e2eTtfa = segmentFirstAudioMs.remove(key) ?: msg.metrics.ttfaMs
                segmentSendTimeNs.remove(key)
                scope.launch {
                    _segmentMetrics.emit(
                        ClientSegmentMetrics(
                            uttId = msg.uttId,
                            segIndex = msg.segIndex,
                            endToEndTtfaMs = e2eTtfa,
                            serverMetrics = msg.metrics,
                        ),
                    )
                }
                segmentCompletions.remove(key)?.complete(true)
            }
            is CancelledAck -> {
                cancelAcks.remove(msg.uttId)?.complete(Unit)
                if (msg.segIndex != null) {
                    segmentCompletions.remove("${msg.uttId}:${msg.segIndex}")?.complete(false)
                } else {
                    segmentCompletions.entries
                        .filter { it.key.startsWith("${msg.uttId}:") }
                        .forEach { it.value.complete(false) }
                }
            }
            is ErrorMessage -> {
                scope.launch { _errors.emit(msg) }
                val err = IllegalStateException("${msg.code}: ${msg.message}")
                msg.uttId?.let { uId ->
                    segmentCompletions.entries
                        .filter { it.key.startsWith("$uId:") }
                        .forEach { it.value.completeExceptionally(err) }
                }
            }
            is PongMessage -> Unit
        }
    }

    private fun handleServerBinary(bytes: ByteArray) {
        val frame = runCatching { PcmFrameCodec.decode(bytes) }.getOrNull() ?: return
        if (cancelledHashes.contains(frame.uttHash)) {
            return // Drop in-flight chunks from a barge-in cancelled utterance
        }
        val uttId = currentUttId
        if (uttId != null && PcmFrameCodec.stableUtteranceHash(uttId) == frame.uttHash) {
            val key = "$uttId:${frame.segIndex}"
            val sentNs = segmentSendTimeNs[key]
            if (sentNs != null && !segmentFirstAudioMs.containsKey(key)) {
                segmentFirstAudioMs[key] = (System.nanoTime() - sentNs) / 1_000_000L
            }
        }
        audioSink.writePcm(frame.pcmBytes)
    }

    private fun failAllPending(t: Throwable) {
        segmentCompletions.values.forEach { it.completeExceptionally(t) }
        segmentCompletions.clear()
        cancelAcks.values.forEach { it.complete(Unit) }
        cancelAcks.clear()
    }
}
