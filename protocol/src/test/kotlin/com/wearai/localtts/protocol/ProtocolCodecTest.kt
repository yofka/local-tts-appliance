package com.wearai.localtts.protocol

import kotlinx.serialization.encodeToString
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ProtocolCodecTest {
    @Test
    fun clientMessagesRoundTrip() {
        val req: ClientMessage = SynthesizeRequest(
            uttId = "utt-001",
            segIndex = 2,
            text = "こんにちは、テストです。",
            language = "ja",
            voiceId = "baritone_warm_jp_v1",
            styleInstruct = "calm and friendly",
        )
        val json = TtsJson.encodeToString<ClientMessage>(req)
        assertTrue(json.contains("\"type\":\"synthesize\""))
        val decoded = TtsJson.decodeFromString<ClientMessage>(json)
        assertEquals(req, decoded)

        val cancel: ClientMessage = CancelRequest(uttId = "utt-001", reason = "barge_in")
        val cancelJson = TtsJson.encodeToString<ClientMessage>(cancel)
        assertEquals(cancel, TtsJson.decodeFromString<ClientMessage>(cancelJson))
    }

    @Test
    fun serverMessagesRoundTrip() {
        val end: ServerMessage = SegmentEnd(
            uttId = "utt-001",
            segIndex = 0,
            metrics = SynthesisMetrics(
                totalAudioMs = 1420,
                ttfaMs = 280,
                totalGenMs = 640,
                rtf = 0.45,
                chunkCount = 6,
            ),
            stopReason = "eos",
        )
        val json = TtsJson.encodeToString<ServerMessage>(end)
        assertTrue(json.contains("\"type\":\"segment_end\""))
        assertEquals(end, TtsJson.decodeFromString<ServerMessage>(json))
    }

    @Test
    fun pcmBinaryFrameRoundTrip() {
        val pcm = ByteArray(960) { (it and 0x7F).toByte() } // 20 ms at 24 kHz mono PCM16
        val hash = PcmFrameCodec.stableUtteranceHash("utt-001")
        val frame = PcmAudioFrame(
            uttHash = hash,
            segIndex = 1,
            seqNo = 3,
            sampleRate = 24_000,
            flags = PcmFrameFlags.FIRST_CHUNK,
            pcmBytes = pcm,
        )

        val encoded = PcmFrameCodec.encode(frame)
        assertEquals(PcmFrameCodec.HEADER_BYTES + pcm.size, encoded.size)
        val decoded = PcmFrameCodec.decode(encoded)
        assertEquals(frame, decoded)
        assertTrue(decoded.isFirstChunk)
        assertFalse(decoded.isLastChunk)
        assertEquals(20L, decoded.durationMs)
        assertArrayEquals(pcm, decoded.pcmBytes)
    }

    @Test(expected = IllegalArgumentException::class)
    fun decodeRejectsBadMagic() {
        val bad = ByteArray(PcmFrameCodec.HEADER_BYTES + 4)
        PcmFrameCodec.decode(bad)
    }

    @Test(expected = IllegalArgumentException::class)
    fun decodeRejectsOddPayloadLength() {
        val valid = PcmFrameCodec.encode(
            PcmAudioFrame(
                uttHash = 1,
                segIndex = 0,
                seqNo = 0,
                sampleRate = 24_000,
                flags = PcmFrameFlags.NONE,
                pcmBytes = ByteArray(4),
            ),
        )
        val truncated = valid.copyOf(valid.size - 1)
        PcmFrameCodec.decode(truncated)
    }
}
