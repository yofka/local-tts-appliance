package com.wearai.localtts.protocol

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

object TtsProtocolConstants {
    const val PROTOCOL_VERSION: Int = 1
    const val DEFAULT_PORT: Int = 8765
    const val DEFAULT_SAMPLE_RATE: Int = 24_000
    const val DEFAULT_CHANNELS: Int = 1
    const val DEFAULT_ENCODING: String = "PCM_16LE"

    const val WS_STREAM_PATH: String = "/v1/tts/stream"
    const val HEALTH_PATH: String = "/health"
    const val VOICES_PATH: String = "/v1/voices"
}

val TtsJson: Json = Json {
    classDiscriminator = "type"
    ignoreUnknownKeys = true
    encodeDefaults = true
    explicitNulls = false
}

@Serializable
sealed interface ClientMessage

@Serializable
@SerialName("synthesize")
data class SynthesizeRequest(
    val uttId: String,
    val segIndex: Int,
    val text: String,
    val language: String = "auto",
    val voiceId: String = "default",
    val styleInstruct: String? = null,
    val sampleRate: Int? = null,
    val maxFrames: Int? = null,
) : ClientMessage

@Serializable
@SerialName("cancel")
data class CancelRequest(
    val uttId: String,
    val reason: String = "barge_in",
) : ClientMessage

@Serializable
@SerialName("ping")
data class PingMessage(
    val clientTimestampMs: Long,
) : ClientMessage

@Serializable
sealed interface ServerMessage

@Serializable
@SerialName("hello")
data class ServerHello(
    val protocolVersion: Int = TtsProtocolConstants.PROTOCOL_VERSION,
    val activeEngine: String,
    val availableVoices: List<VoiceInfo>,
    val sampleRate: Int = TtsProtocolConstants.DEFAULT_SAMPLE_RATE,
    val thermalState: String = "NONE",
) : ServerMessage

@Serializable
@SerialName("segment_start")
data class SegmentStart(
    val uttId: String,
    val uttHash: Int,
    val segIndex: Int,
    val sampleRate: Int,
    val channels: Int = TtsProtocolConstants.DEFAULT_CHANNELS,
    val encoding: String = TtsProtocolConstants.DEFAULT_ENCODING,
) : ServerMessage

@Serializable
@SerialName("segment_end")
data class SegmentEnd(
    val uttId: String,
    val segIndex: Int,
    val metrics: SynthesisMetrics,
    val stopReason: String = "eos",
) : ServerMessage

@Serializable
@SerialName("cancelled")
data class CancelledAck(
    val uttId: String,
    val segIndex: Int? = null,
) : ServerMessage

@Serializable
@SerialName("error")
data class ErrorMessage(
    val uttId: String? = null,
    val code: String,
    val message: String,
    val recoverable: Boolean = true,
) : ServerMessage

@Serializable
@SerialName("pong")
data class PongMessage(
    val clientTimestampMs: Long,
    val serverTimestampMs: Long,
) : ServerMessage

@Serializable
data class ChunkTimingRecord(
    val seqNo: Int,
    val genStartMs: Long,
    val genEndMs: Long,
    val sendStartMs: Long,
    val sendEndMs: Long,
    val audioMs: Long,
)

@Serializable
data class SynthesisMetrics(
    val totalAudioMs: Long,
    val ttfaMs: Long,
    val totalGenMs: Long,
    val rtf: Double,
    val chunkCount: Int,
    val prefillStartMs: Long = 0L,
    val prefillEndMs: Long = 0L,
    val chunkTimings: List<ChunkTimingRecord> = emptyList(),
)

@Serializable
data class VoiceInfo(
    val id: String,
    val displayName: String,
    val language: String = "multilingual",
    val ready: Boolean = true,
)

@Serializable
data class VoicesResponse(
    val activeVoiceId: String,
    val voices: List<VoiceInfo>,
)

@Serializable
data class HealthResponse(
    val status: String,
    val protocolVersion: Int = TtsProtocolConstants.PROTOCOL_VERSION,
    val activeEngine: String,
    val activeVoiceId: String,
    val sampleRate: Int,
    val thermalState: String,
    val memoryPssMb: Int,
    val activeConnections: Int,
    val localAddresses: List<String> = emptyList(),
)
