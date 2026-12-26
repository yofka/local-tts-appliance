package com.wearai.localtts.server.engine

import com.wearai.localtts.protocol.VoiceInfo
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.roundToInt

/**
 * Remote offloading TTS engine targeting `w-okada/irodori-tts-server` (C++ desktop/LAN server)
 * over WebSocket (`GET /ws/speak`) and REST (`GET /api/v1/voices`, `GET /api/v1/status`).
 *
 * Protocol:
 *  - Client sends JSON request on `/ws/speak`:
 *    `{"text", "voice_id", "voice_caption", "style_caption", "seed", "speed", "split"}`
 *  - Server streams `accepted` (`sample_rate`), `segment`, binary `float32 LE` mono frames,
 *    and terminal `done` (`stats.first_audio_ms`, `stats.total_ms`) / `cancelled` / `failed`.
 *  - Client sends `{"type":"cancel"}` for instant barge-in cancellation.
 *  - Binary `float32 LE` frames are converted in-stream to `PCM16LE` [PcmAudioChunk]s.
 */
class RemoteIrodoriServerEngine(
    private val httpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(0, TimeUnit.MILLISECONDS) // WebSocket streaming
        .pingInterval(15, TimeUnit.SECONDS)
        .build(),
) : TtsEngine {

    override val id: String = ENGINE_ID

    private val json = Json { ignoreUnknownKeys = true }

    @Volatile
    private var initialized: Boolean = false

    @Volatile
    private var runtimeConfig: EngineRuntimeConfig = EngineRuntimeConfig()

    @Volatile
    private var httpBaseUrl: String = DEFAULT_BASE_URL

    @Volatile
    private var wsSpeakUrl: String = toWebSocketSpeakUrl(DEFAULT_BASE_URL)

    @Volatile
    private var bearerToken: String = ""

    @Volatile
    private var activeSampleRate: Int = DEFAULT_SAMPLE_RATE

    @Volatile
    private var activeVoiceId: String = ""

    @Volatile
    private var activeVoiceCaption: String? = null

    @Volatile
    private var cachedRemoteVoices: List<VoiceInfo> = emptyList()

    @Volatile
    private var lastStatsSummary: String = ""

    val runtimeDiagnostics: String
        get() = buildString {
            append("w-okada/irodori-tts-server | url=").append(httpBaseUrl)
            append(" | sr=").append(activeSampleRate).append("Hz")
            append(" | voices=").append(cachedRemoteVoices.size)
            if (bearerToken.isNotEmpty()) append(" | auth=bearer")
            if (lastStatsSummary.isNotEmpty()) append(" | ").append(lastStatsSummary)
        }

    fun availableRemoteVoices(): List<VoiceInfo> = cachedRemoteVoices

    fun setActiveVoiceAndStyle(voiceId: String?, styleInstruct: String? = null) {
        val cleaned = voiceId?.trim().orEmpty()
        activeVoiceId = cleaned
        val caption = styleInstruct?.trim()?.ifEmpty { null }
            ?: EngineVoiceCatalog.resolveIrodoriCaption(cleaned, "")
        activeVoiceCaption = caption
    }

    override val capabilities: EngineCapabilities
        get() = EngineCapabilities(
            supportedLanguages = setOf("auto", "ja", "japanese", "en"),
            nativeSampleRate = activeSampleRate,
            supportsStyleInstruct = true,
            supportsStreaming = true,
            requiresReferenceAudio = false,
        )

    override val isReady: Boolean
        get() = initialized

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) = withContext(Dispatchers.IO) {
        val rawUrl = config.remoteIrodoriBaseUrl.trim().ifEmpty { DEFAULT_BASE_URL }
        httpBaseUrl = normalizeHttpBaseUrl(rawUrl)
        wsSpeakUrl = toWebSocketSpeakUrl(httpBaseUrl)
        bearerToken = config.remoteIrodoriToken.trim()
        runtimeConfig = config
        activeSampleRate = DEFAULT_SAMPLE_RATE
        lastStatsSummary = ""

        // Probe server voices (non-fatal if server starts up later, but populates voice list immediately when reachable)
        cachedRemoteVoices = runCatching { fetchRemoteVoices() }.getOrDefault(emptyList())
        if (config.defaultVoiceId.isNotBlank() || config.defaultStyleInstruct.isNotBlank()) {
            setActiveVoiceAndStyle(config.defaultVoiceId, config.defaultStyleInstruct)
        }
        initialized = true
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) {
        setActiveVoiceAndStyle(profile.id, null)
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = callbackFlow {
        check(initialized) { "$ENGINE_ID is not initialized" }
        if (cancelFlag.get()) {
            close()
            return@callbackFlow
        }

        val reqBuilder = Request.Builder().url(wsSpeakUrl)
        if (bearerToken.isNotEmpty()) {
            reqBuilder.header("Authorization", "Bearer $bearerToken")
        }

        val seqNo = AtomicInteger(0)
        val currentSampleRate = AtomicInteger(activeSampleRate)
        val totalSamples = AtomicLong(0L)
        val startNs = System.nanoTime()
        val firstAudioMs = AtomicLong(-1L)
        val finished = AtomicBoolean(false)
        val completedNormally = AtomicBoolean(false)

        val speakPayload = buildSpeakRequestJson(request)

        val ws = httpClient.newWebSocket(
            reqBuilder.build(),
            object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    if (cancelFlag.get()) {
                        webSocket.send("""{"type":"cancel"}""")
                        webSocket.close(1000, "cancelled")
                        if (finished.compareAndSet(false, true)) close()
                        return
                    }
                    webSocket.send(speakPayload)
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    if (cancelFlag.get()) {
                        webSocket.send("""{"type":"cancel"}""")
                        webSocket.close(1000, "cancelled")
                        if (finished.compareAndSet(false, true)) close()
                        return
                    }
                    val raw = bytes.toByteArray()
                    if (raw.size < 4) return
                    val pcm16 = float32LeBytesToPcm16Le(raw)
                    if (pcm16.isEmpty()) return
                    if (firstAudioMs.get() < 0L) {
                        firstAudioMs.compareAndSet(-1L, (System.nanoTime() - startNs) / 1_000_000L)
                    }
                    totalSamples.addAndGet((pcm16.size / 2).toLong())
                    val sent = trySend(
                        PcmAudioChunk(
                            seqNo = seqNo.getAndIncrement(),
                            sampleRate = currentSampleRate.get(),
                            pcmBytes = pcm16,
                            isLast = false,
                        ),
                    )
                    if (!sent.isSuccess || cancelFlag.get()) {
                        webSocket.send("""{"type":"cancel"}""")
                        webSocket.close(1000, "cancelled")
                        if (finished.compareAndSet(false, true)) close()
                    }
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    val obj = runCatching { json.parseToJsonElement(text).jsonObject }.getOrNull() ?: return
                    when (obj["type"]?.jsonPrimitive?.contentOrNull?.lowercase()) {
                        "accepted" -> {
                            val sr = obj["sample_rate"]?.jsonPrimitive?.intOrNull
                            if (sr != null && sr >= 8_000) {
                                currentSampleRate.set(sr)
                                activeSampleRate = sr
                            }
                        }
                        "done" -> {
                            val wallMs = (System.nanoTime() - startNs) / 1_000_000L
                            val stats = obj["stats"] as? JsonObject
                            val srvFirstMs = stats?.get("first_audio_ms")?.jsonPrimitive?.doubleOrNull?.roundToInt()
                            val srvTotalMs = stats?.get("total_ms")?.jsonPrimitive?.doubleOrNull?.roundToInt()
                            val sr = currentSampleRate.get()
                            val audMs = if (sr > 0) (totalSamples.get() * 1000L) / sr else 0L
                            lastStatsSummary = "last(ttfa=${firstAudioMs.get().coerceAtLeast(0)}ms,srv1st=${srvFirstMs ?: "-"}ms,srvTot=${srvTotalMs ?: "-"}ms,wall=${wallMs}ms,aud=${audMs}ms)"
                            if (!cancelFlag.get()) {
                                trySend(
                                    PcmAudioChunk(
                                        seqNo = seqNo.getAndIncrement(),
                                        sampleRate = sr,
                                        pcmBytes = ByteArray(0),
                                        isLast = true,
                                    ),
                                )
                                completedNormally.set(true)
                            }
                            webSocket.close(1000, "done")
                            if (finished.compareAndSet(false, true)) close()
                        }
                        "cancelled" -> {
                            webSocket.close(1000, "cancelled")
                            if (finished.compareAndSet(false, true)) close()
                        }
                        "failed", "error" -> {
                            val errMsg = obj["error"]?.jsonPrimitive?.contentOrNull
                                ?: obj["message"]?.jsonPrimitive?.contentOrNull
                                ?: text
                            webSocket.close(1011, "server_error")
                            if (finished.compareAndSet(false, true)) {
                                close(IllegalStateException("Remote irodori-tts-server error: $errMsg"))
                            }
                        }
                    }
                }

                override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                    if (finished.compareAndSet(false, true)) {
                        if (cancelFlag.get()) {
                            close()
                        } else {
                            val codeNote = response?.code?.let { " (HTTP $it)" }.orEmpty()
                            close(IllegalStateException("Remote irodori-tts-server connection failed$codeNote: ${t.message}", t))
                        }
                    }
                }

                override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                    if (finished.compareAndSet(false, true)) {
                        close()
                    }
                }
            },
        )

        awaitClose {
            if (!completedNormally.get()) {
                cancelFlag.set(true)
                if (finished.compareAndSet(false, true)) {
                    runCatching { ws.send("""{"type":"cancel"}""") }
                    runCatching { ws.close(1000, "client_closed") }
                }
            }
        }
    }

    override suspend fun release() {
        initialized = false
        cachedRemoteVoices = emptyList()
        lastStatsSummary = ""
    }

    private fun fetchRemoteVoices(): List<VoiceInfo> {
        val reqBuilder = Request.Builder().url("$httpBaseUrl/api/v1/voices")
        if (bearerToken.isNotEmpty()) {
            reqBuilder.header("Authorization", "Bearer $bearerToken")
        }
        httpClient.newCall(reqBuilder.build()).execute().use { resp ->
            if (!resp.isSuccessful) return emptyList()
            val body = resp.body?.string().orEmpty()
            if (body.isBlank()) return emptyList()
            return parseVoicesJson(body)
        }
    }

    private fun buildSpeakRequestJson(request: EngineSynthesisRequest): String {
        val reqVoice = request.voiceId.trim().takeIf {
            it.isNotEmpty() &&
                !it.equals(VoiceProfileStore.DEFAULT_MOCK_VOICE_ID, ignoreCase = true) &&
                !it.equals(EngineVoiceCatalog.IRODORI_AUTO_VOICE_ID, ignoreCase = true) &&
                !it.equals(EngineVoiceCatalog.IRODORI_CUSTOM_VOICE_ID, ignoreCase = true)
        }
        val isCaptionPreset = reqVoice != null && EngineVoiceCatalog.IRODORI_CAPTION_VOICES.any { it.id == reqVoice }
        val remoteVoiceId = when {
            reqVoice != null && !isCaptionPreset -> reqVoice
            activeVoiceId.isNotEmpty() &&
                !activeVoiceId.equals(EngineVoiceCatalog.IRODORI_AUTO_VOICE_ID, ignoreCase = true) &&
                !activeVoiceId.equals(EngineVoiceCatalog.IRODORI_CUSTOM_VOICE_ID, ignoreCase = true) &&
                EngineVoiceCatalog.IRODORI_CAPTION_VOICES.none { it.id == activeVoiceId } -> activeVoiceId
            else -> ""
        }

        val reqInstruct = request.styleInstruct?.trim().orEmpty()
        var voiceCaption = ""
        var styleCaption = ""
        if (reqInstruct.isNotEmpty()) {
            val vLine = reqInstruct.lineSequence().firstOrNull { it.startsWith("voice:", ignoreCase = true) }
            val sLine = reqInstruct.lineSequence().firstOrNull { it.startsWith("style:", ignoreCase = true) }
            if (vLine != null || sLine != null) {
                voiceCaption = vLine?.substringAfter(':')?.trim().orEmpty()
                styleCaption = sLine?.substringAfter(':')?.trim().orEmpty()
            } else if (remoteVoiceId.isNotEmpty()) {
                styleCaption = reqInstruct
            } else {
                voiceCaption = reqInstruct
            }
        } else if (remoteVoiceId.isEmpty()) {
            voiceCaption = EngineVoiceCatalog.resolveIrodoriCaption(request.voiceId, "")
                ?: activeVoiceCaption.orEmpty()
        }

        val obj = buildJsonObject {
            put("text", JsonPrimitive(request.text))
            if (remoteVoiceId.isNotEmpty()) put("voice_id", JsonPrimitive(remoteVoiceId))
            if (voiceCaption.isNotEmpty()) put("voice_caption", JsonPrimitive(voiceCaption))
            if (styleCaption.isNotEmpty()) put("style_caption", JsonPrimitive(styleCaption))
            put("seed", JsonPrimitive(DEFAULT_SEED))
            val effectiveSpeed = (request.speechRate ?: runtimeConfig.remoteIrodoriSpeed).coerceIn(0.5f, 2.0f)
            put("speed", JsonPrimitive(effectiveSpeed.toDouble()))
            put("split", JsonPrimitive(runtimeConfig.remoteIrodoriSplit))
        }
        return obj.toString()
    }

    internal fun parseVoicesJson(raw: String): List<VoiceInfo> {
        val elem = runCatching { json.parseToJsonElement(raw) }.getOrNull() ?: return emptyList()
        val arr = when (elem) {
            is JsonArray -> elem
            is JsonObject -> elem["voices"] as? JsonArray ?: return emptyList()
            else -> return emptyList()
        }
        return arr.mapNotNull { item ->
            val o = item as? JsonObject ?: return@mapNotNull null
            val vid = o["id"]?.jsonPrimitive?.contentOrNull
                ?: o["voice_id"]?.jsonPrimitive?.contentOrNull
                ?: return@mapNotNull null
            val name = o["name"]?.jsonPrimitive?.contentOrNull
                ?: o["display_name"]?.jsonPrimitive?.contentOrNull
                ?: vid
            val lang = o["language"]?.jsonPrimitive?.contentOrNull ?: "ja"
            VoiceInfo(id = vid, displayName = name, language = lang, ready = true)
        }
    }

    companion object {
        const val ENGINE_ID = "irodori-remote-server"
        const val DEFAULT_BASE_URL = "http://127.0.0.1:18889"
        const val DEFAULT_SAMPLE_RATE = 24_000
        private const val DEFAULT_SEED = 42

        internal fun normalizeHttpBaseUrl(raw: String): String {
            var s = raw.trim().trimEnd('/')
            if (s.startsWith("ws://", ignoreCase = true)) {
                s = "http://" + s.substring(5)
            } else if (s.startsWith("wss://", ignoreCase = true)) {
                s = "https://" + s.substring(6)
            } else if (!s.startsWith("http://", ignoreCase = true) && !s.startsWith("https://", ignoreCase = true)) {
                s = "http://$s"
            }
            if (s.endsWith("/ws/speak", ignoreCase = true)) {
                s = s.dropLast("/ws/speak".length)
            }
            return s.trimEnd('/')
        }

        internal fun toWebSocketSpeakUrl(httpBase: String): String {
            val normalized = normalizeHttpBaseUrl(httpBase)
            val wsBase = when {
                normalized.startsWith("https://", ignoreCase = true) -> "wss://" + normalized.substring(8)
                normalized.startsWith("http://", ignoreCase = true) -> "ws://" + normalized.substring(7)
                else -> "ws://$normalized"
            }
            return "$wsBase/ws/speak"
        }

        internal fun float32LeBytesToPcm16Le(floatBytes: ByteArray): ByteArray {
            val sampleCount = floatBytes.size / 4
            if (sampleCount <= 0) return ByteArray(0)
            val inBuf = ByteBuffer.wrap(floatBytes, 0, sampleCount * 4).order(ByteOrder.LITTLE_ENDIAN)
            val outBytes = ByteArray(sampleCount * 2)
            val outBuf = ByteBuffer.wrap(outBytes).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until sampleCount) {
                val sample = inBuf.float.coerceIn(-1.0f, 1.0f)
                outBuf.putShort((sample * 32767.0f).roundToInt().toShort())
            }
            return outBytes
        }
    }
}
