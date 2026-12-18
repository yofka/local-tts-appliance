package com.wearai.localtts.server.client

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

/**
 * Pure-Kotlin RIFF/WAV (16-bit PCM mono) codec and lightweight waveform peak extractor.
 */
object WavCodec {
    private const val WAV_HEADER_SIZE = 44

    fun encodePcm16MonoToWav(pcm: ByteArray, sampleRate: Int): ByteArray {
        val sr = sampleRate.coerceAtLeast(8_000)
        val channels = 1
        val bitsPerSample = 16
        val byteRate = sr * channels * (bitsPerSample / 8)
        val blockAlign = channels * (bitsPerSample / 8)
        val dataSize = pcm.size
        val riffChunkSize = 36 + dataSize

        val out = ByteArray(WAV_HEADER_SIZE + dataSize)
        val buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)

        // RIFF header
        buf.put('R'.code.toByte())
        buf.put('I'.code.toByte())
        buf.put('F'.code.toByte())
        buf.put('F'.code.toByte())
        buf.putInt(riffChunkSize)
        buf.put('W'.code.toByte())
        buf.put('A'.code.toByte())
        buf.put('V'.code.toByte())
        buf.put('E'.code.toByte())

        // fmt subchunk
        buf.put('f'.code.toByte())
        buf.put('m'.code.toByte())
        buf.put('t'.code.toByte())
        buf.put(' '.code.toByte())
        buf.putInt(16) // PCM fmt chunk size
        buf.putShort(1) // AudioFormat = 1 (PCM)
        buf.putShort(channels.toShort())
        buf.putInt(sr)
        buf.putInt(byteRate)
        buf.putShort(blockAlign.toShort())
        buf.putShort(bitsPerSample.toShort())

        // data subchunk
        buf.put('d'.code.toByte())
        buf.put('a'.code.toByte())
        buf.put('t'.code.toByte())
        buf.put('a'.code.toByte())
        buf.putInt(dataSize)
        buf.put(pcm)
        return out
    }

    /**
     * Decodes a standard 16-bit mono RIFF/WAV byte array into `(pcmBytes, sampleRate)`.
     */
    fun decodeWavToPcm16Mono(wavBytes: ByteArray): Pair<ByteArray, Int> {
        require(wavBytes.size >= WAV_HEADER_SIZE) { "WAV data too short: ${wavBytes.size} bytes" }
        val buf = ByteBuffer.wrap(wavBytes).order(ByteOrder.LITTLE_ENDIAN)
        val riff = String(wavBytes, 0, 4, Charsets.US_ASCII)
        val wave = String(wavBytes, 8, 4, Charsets.US_ASCII)
        require(riff == "RIFF" && wave == "WAVE") { "Invalid WAV header" }

        var sampleRate = 24_000
        var offset = 12
        while (offset + 8 <= wavBytes.size) {
            val chunkId = String(wavBytes, offset, 4, Charsets.US_ASCII)
            val chunkSize = buf.getInt(offset + 4).coerceAtLeast(0)
            val dataOffset = offset + 8
            if (chunkId == "fmt " && dataOffset + 8 <= wavBytes.size) {
                sampleRate = buf.getInt(dataOffset + 4).coerceAtLeast(8_000)
            } else if (chunkId == "data") {
                val end = (dataOffset + chunkSize).coerceAtMost(wavBytes.size)
                return wavBytes.copyOfRange(dataOffset, end) to sampleRate
            }
            offset = dataOffset + chunkSize + (chunkSize and 1)
        }
        return wavBytes.copyOfRange(WAV_HEADER_SIZE, wavBytes.size) to sampleRate
    }

    /**
     * Extracts [bucketCount] normalized amplitude peaks in `0.05f..1.0f` from 16-bit little-endian PCM.
     */
    fun extractWaveformPeaks(pcm: ByteArray, bucketCount: Int = DEFAULT_WAVEFORM_BUCKETS): List<Float> {
        if (bucketCount <= 0) return emptyList()
        val totalSamples = pcm.size / 2
        if (totalSamples <= 0) return List(bucketCount) { 0.08f }

        val rawPeaks = FloatArray(bucketCount)
        var globalMax = 0f
        for (b in 0 until bucketCount) {
            val startSample = (b.toLong() * totalSamples / bucketCount).toInt()
            val endSample = (((b + 1).toLong() * totalSamples) / bucketCount).toInt()
                .coerceAtLeast(startSample + 1)
                .coerceAtMost(totalSamples)
            var peak = 0
            // Stride if bucket is very large so peak extraction stays sub-millisecond
            val stride = ((endSample - startSample) / 256).coerceAtLeast(1)
            var s = startSample
            while (s < endSample) {
                val idx = s * 2
                val lo = pcm[idx].toInt() and 0xFF
                val hi = pcm[idx + 1].toInt()
                val sample = (hi shl 8) or lo
                val mag = abs(sample)
                if (mag > peak) peak = mag
                s += stride
            }
            val norm = peak / 32768f
            rawPeaks[b] = norm
            if (norm > globalMax) globalMax = norm
        }

        val scale = if (globalMax > 0.02f) 1f / globalMax else 1f
        return rawPeaks.map { v -> (v * scale).coerceIn(0.05f, 1.0f) }
    }

    const val DEFAULT_WAVEFORM_BUCKETS = 48
}
