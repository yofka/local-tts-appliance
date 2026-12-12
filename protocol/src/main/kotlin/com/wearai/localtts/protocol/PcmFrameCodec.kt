package com.wearai.localtts.protocol

import java.nio.ByteBuffer
import java.nio.ByteOrder

object PcmFrameFlags {
    const val NONE: Int = 0
    const val FIRST_CHUNK: Int = 1 shl 0
    const val LAST_CHUNK: Int = 1 shl 1
}

/**
 * Binary WebSocket frame carrying a Raw PCM16LE mono audio chunk.
 *
 * Wire layout (24-byte fixed header, Little Endian):
 *   [0..3]   magic       : "LTTS" (0x5354544C LE)
 *   [4..5]   version     : UInt16 (1)
 *   [6..7]   flags       : UInt16 (bit0 = FIRST_CHUNK, bit1 = LAST_CHUNK)
 *   [8..11]  uttHash     : Int32  (FNV-1a 32-bit hash of uttId)
 *   [12..15] segIndex    : Int32  (sentence/clause segment index)
 *   [16..19] seqNo       : Int32  (0-based chunk sequence number inside segment)
 *   [20..23] sampleRate  : Int32  (e.g. 24000 or 44100)
 *   [24..]   pcmBytes    : Raw signed 16-bit LE mono PCM samples
 */
data class PcmAudioFrame(
    val uttHash: Int,
    val segIndex: Int,
    val seqNo: Int,
    val sampleRate: Int,
    val flags: Int,
    val pcmBytes: ByteArray,
) {
    val isFirstChunk: Boolean get() = (flags and PcmFrameFlags.FIRST_CHUNK) != 0
    val isLastChunk: Boolean get() = (flags and PcmFrameFlags.LAST_CHUNK) != 0

    val durationMs: Long
        get() {
            if (sampleRate <= 0 || pcmBytes.isEmpty()) return 0L
            val samples = pcmBytes.size / 2
            return (samples * 1000L) / sampleRate
        }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PcmAudioFrame) return false
        return uttHash == other.uttHash &&
            segIndex == other.segIndex &&
            seqNo == other.seqNo &&
            sampleRate == other.sampleRate &&
            flags == other.flags &&
            pcmBytes.contentEquals(other.pcmBytes)
    }

    override fun hashCode(): Int {
        var result = uttHash
        result = 31 * result + segIndex
        result = 31 * result + seqNo
        result = 31 * result + sampleRate
        result = 31 * result + flags
        result = 31 * result + pcmBytes.contentHashCode()
        return result
    }
}

object PcmFrameCodec {
    const val HEADER_BYTES: Int = 24
    // ASCII 'L','T','T','S' stored in little-endian int32
    const val MAGIC: Int = 0x5354544C

    /**
     * Deterministic FNV-1a 32-bit hash so client and server always derive the exact same uttHash.
     */
    fun stableUtteranceHash(uttId: String): Int {
        var hash = 0x811C9DC5.toInt()
        for (b in uttId.encodeToByteArray()) {
            hash = hash xor (b.toInt() and 0xFF)
            hash *= 0x01000193
        }
        return hash
    }

    fun encode(frame: PcmAudioFrame): ByteArray {
        require(frame.sampleRate > 0) { "sampleRate must be positive: ${frame.sampleRate}" }
        require(frame.pcmBytes.size % 2 == 0) { "PCM16LE payload must be 2-byte aligned" }

        val out = ByteArray(HEADER_BYTES + frame.pcmBytes.size)
        val buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(MAGIC)
        buf.putShort(TtsProtocolConstants.PROTOCOL_VERSION.toShort())
        buf.putShort(frame.flags.toShort())
        buf.putInt(frame.uttHash)
        buf.putInt(frame.segIndex)
        buf.putInt(frame.seqNo)
        buf.putInt(frame.sampleRate)
        System.arraycopy(frame.pcmBytes, 0, out, HEADER_BYTES, frame.pcmBytes.size)
        return out
    }

    fun decode(bytes: ByteArray): PcmAudioFrame {
        require(bytes.size >= HEADER_BYTES) {
            "Binary frame too short: ${bytes.size} < $HEADER_BYTES"
        }
        val payloadSize = bytes.size - HEADER_BYTES
        require(payloadSize % 2 == 0) {
            "PCM16LE payload size must be even: $payloadSize"
        }

        val buf = ByteBuffer.wrap(bytes, 0, HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        val magic = buf.int
        require(magic == MAGIC) {
            "Invalid LTTS frame magic: 0x${magic.toUInt().toString(16)}"
        }
        val version = buf.short.toInt() and 0xFFFF
        require(version == TtsProtocolConstants.PROTOCOL_VERSION) {
            "Unsupported LTTS frame version: $version"
        }
        val flags = buf.short.toInt() and 0xFFFF
        val uttHash = buf.int
        val segIndex = buf.int
        val seqNo = buf.int
        val sampleRate = buf.int
        require(sampleRate > 0) { "Invalid sampleRate: $sampleRate" }

        val payload = bytes.copyOfRange(HEADER_BYTES, bytes.size)
        return PcmAudioFrame(
            uttHash = uttHash,
            segIndex = segIndex,
            seqNo = seqNo,
            sampleRate = sampleRate,
            flags = flags,
            pcmBytes = payload,
        )
    }
}
