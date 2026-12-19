package com.wearai.localtts.server.engine

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin DSP & tensor helpers matching `moonbox-dev/Seed-VC-v2-ONNX` (`int8/pipeline.py`):
 *  - `mel(wav22, basis)`: 22.05 kHz, n_fft=1024, hop=256, 80 mel bins, reflect pad 384, periodic Hann
 *  - `kaldiFbank(wav16)`: 16 kHz, 25/10 ms Povey window, DC removal, pre-emphasis 0.97, 80 Kaldi mel bins
 *  - `loadMelBasisNpy(file)`: NumPy `.npy` reader for `(80, 513)` `<f4` mel filterbank matrix
 *  - `nearest(tokens, n)`: nearest-neighbor index interpolation matching `F.interpolate(mode='nearest')`
 *  - `crossfade(a, b, overlap)`: cos^2 overlap crossfade for >30s chunked inference
 */
internal object SeedVcAudioFeatures {
    const val OUTPUT_SAMPLE_RATE = 22_050
    const val CONTENT_SAMPLE_RATE = 16_000
    const val HOP_LENGTH = 256
    const val N_FFT = 1024
    const val MEL_BINS = 80
    const val FREQ_BINS = N_FFT / 2 + 1 // 513
    const val CONTEXT_SECONDS = 30
    const val OVERLAP_FRAMES = 16

    private const val KALDI_FRAME_LENGTH = 400
    private const val KALDI_FRAME_SHIFT = 160
    private const val KALDI_N_FFT = 512
    private const val FLOAT32_EPS = 1.1920929e-7

    private val hannWindow1024: FloatArray by lazy {
        FloatArray(N_FFT) { i ->
            (0.5 - 0.5 * cos(2.0 * PI * i / N_FFT)).toFloat()
        }
    }

    private val poveyWindow400: DoubleArray by lazy {
        DoubleArray(KALDI_FRAME_LENGTH) { i ->
            (0.5 - 0.5 * cos(2.0 * PI * i / (KALDI_FRAME_LENGTH - 1))).pow(0.85)
        }
    }

    private val kaldiMelBank: Array<DoubleArray> by lazy {
        fun melScale(hz: Double): Double = 1127.0 * ln(1.0 + hz / 700.0)
        val lowMel = melScale(20.0)
        val highMel = melScale(8000.0)
        val centers = DoubleArray(MEL_BINS + 2) { m ->
            lowMel + (highMel - lowMel) * m / (MEL_BINS + 1)
        }
        val halfFft = KALDI_N_FFT / 2
        val fftMels = DoubleArray(halfFft) { k ->
            melScale(k * 16000.0 / KALDI_N_FFT)
        }
        Array(MEL_BINS) { m ->
            val l = centers[m]
            val c = centers[m + 1]
            val r = centers[m + 2]
            DoubleArray(halfFft + 1) { k ->
                if (k >= halfFft) {
                    0.0
                } else {
                    val v = min((fftMels[k] - l) / (c - l), (r - fftMels[k]) / (r - c))
                    max(0.0, v)
                }
            }
        }
    }

    /**
     * Loads a NumPy `.npy` v1/v2 file containing float32 (`<f4`) or float64 (`<f8`) mel filterbank
     * values with shape `(80, 513)`. Falls back to Slaney mel filterbank if the file is absent.
     */
    fun loadMelBasisOrDefault(npyFile: File?): FloatArray {
        if (npyFile != null && npyFile.isFile) {
            runCatching { return loadMelBasisNpy(npyFile) }
        }
        return buildDefaultSlaneyMelBasis()
    }

    fun loadMelBasisNpy(npyFile: File): FloatArray {
        val bytes = npyFile.readBytes()
        require(bytes.size >= 10) { "Invalid .npy file (too small): ${npyFile.name}" }
        require(
            bytes[0] == 0x93.toByte() &&
                bytes[1] == 'N'.code.toByte() &&
                bytes[2] == 'U'.code.toByte() &&
                bytes[3] == 'M'.code.toByte() &&
                bytes[4] == 'P'.code.toByte() &&
                bytes[5] == 'Y'.code.toByte(),
        ) { "Invalid .npy magic header in ${npyFile.name}" }

        val major = bytes[6].toInt() and 0xFF
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val headerLen: Int
        val dataOffset: Int
        if (major == 1) {
            headerLen = bb.getShort(8).toInt() and 0xFFFF
            dataOffset = 10 + headerLen
        } else {
            headerLen = bb.getInt(8)
            dataOffset = 12 + headerLen
        }
        val header = String(bytes, dataOffset - headerLen, headerLen, Charsets.US_ASCII)
        val expectedCount = MEL_BINS * FREQ_BINS

        return when {
            header.contains("'<f4'") || header.contains("\"<f4\"") -> {
                require(bytes.size - dataOffset >= expectedCount * 4) {
                    "mel_basis.npy truncated: expected ${expectedCount * 4} bytes"
                }
                val dataBuf = ByteBuffer.wrap(bytes, dataOffset, expectedCount * 4).order(ByteOrder.LITTLE_ENDIAN)
                FloatArray(expectedCount) { dataBuf.float }
            }
            header.contains("'<f8'") || header.contains("\"<f8\"") -> {
                require(bytes.size - dataOffset >= expectedCount * 8) {
                    "mel_basis.npy truncated: expected ${expectedCount * 8} bytes"
                }
                val dataBuf = ByteBuffer.wrap(bytes, dataOffset, expectedCount * 8).order(ByteOrder.LITTLE_ENDIAN)
                FloatArray(expectedCount) { dataBuf.double.toFloat() }
            }
            else -> error("Unsupported .npy dtype in ${npyFile.name}: $header")
        }
    }

    /**
     * Slaney-normalized mel filterbank fallback matching `librosa.filters.mel(sr=22050, n_fft=1024, n_mels=80)`.
     */
    fun buildDefaultSlaneyMelBasis(
        sr: Int = OUTPUT_SAMPLE_RATE,
        nFft: Int = N_FFT,
        nMels: Int = MEL_BINS,
        fMin: Double = 0.0,
        fMax: Double = sr / 2.0,
    ): FloatArray {
        val fSp = 200.0 / 3.0
        val minLogHz = 1000.0
        val minLogMel = minLogHz / fSp
        val logStep = ln(6.4) / 27.0

        fun hzToMel(hz: Double): Double =
            if (hz < minLogHz) hz / fSp else minLogMel + ln(hz / minLogHz) / logStep

        fun melToHz(mel: Double): Double =
            if (mel < minLogMel) mel * fSp else minLogHz * kotlin.math.exp(logStep * (mel - minLogMel))

        val melMin = hzToMel(fMin)
        val melMax = hzToMel(fMax)
        val melPoints = DoubleArray(nMels + 2) { i -> melMin + (melMax - melMin) * i / (nMels + 1) }
        val hzPoints = DoubleArray(nMels + 2) { i -> melToHz(melPoints[i]) }
        val nFreqs = nFft / 2 + 1
        val fftFreqs = DoubleArray(nFreqs) { k -> k * sr.toDouble() / nFft.toDouble() }

        val basis = FloatArray(nMels * nFreqs)
        for (m in 0 until nMels) {
            val fLeft = hzPoints[m]
            val fCenter = hzPoints[m + 1]
            val fRight = hzPoints[m + 2]
            val enorm = 2.0 / (fRight - fLeft)
            val rowOffset = m * nFreqs
            for (k in 0 until nFreqs) {
                val freq = fftFreqs[k]
                val lower = (freq - fLeft) / (fCenter - fLeft)
                val upper = (fRight - freq) / (fRight - fCenter)
                val w = max(0.0, min(lower, upper)) * enorm
                basis[rowOffset + k] = w.toFloat()
            }
        }
        return basis
    }

    /**
     * Computes log-mel spectrogram matching `pipeline.py:mel(wav22, basis)`.
     * Returns pair `(flatData, frames)` where `flatData` has C-order shape `[1, 80, frames]`.
     */
    fun computeMelSpectrogram(wav22: FloatArray, melBasis: FloatArray): Pair<FloatArray, Int> {
        val pad = (N_FFT - HOP_LENGTH) / 2 // 384
        val padded = reflectPad(wav22, pad)
        val frames = max(1, 1 + (padded.size - N_FFT) / HOP_LENGTH)

        val re = DoubleArray(N_FFT)
        val im = DoubleArray(N_FFT)
        val mag = FloatArray(FREQ_BINS)
        val out = FloatArray(MEL_BINS * frames)

        for (frame in 0 until frames) {
            val start = frame * HOP_LENGTH
            for (i in 0 until N_FFT) {
                val sample = if (start + i < padded.size) padded[start + i] else 0f
                re[i] = (sample * hannWindow1024[i]).toDouble()
                im[i] = 0.0
            }
            fftRadix2(re, im)
            for (k in 0 until FREQ_BINS) {
                mag[k] = sqrt(re[k] * re[k] + im[k] * im[k] + 1e-9).toFloat()
            }
            for (m in 0 until MEL_BINS) {
                var sum = 0.0
                val rowOff = m * FREQ_BINS
                for (k in 0 until FREQ_BINS) {
                    sum += melBasis[rowOff + k].toDouble() * mag[k].toDouble()
                }
                out[m * frames + frame] = ln(max(sum, 1e-5)).toFloat()
            }
        }
        return out to frames
    }

    /**
     * Computes Kaldi 80-bin fbank matching `pipeline.py:kaldi_fbank(wav16)` with per-bin mean subtraction
     * ready for `campplus.onnx` input `feat` with shape `[1, frames, 80]`.
     */
    fun computeKaldiFbankCentered(wav16: FloatArray): Pair<FloatArray, Int> {
        val x = if (wav16.size >= KALDI_FRAME_LENGTH) {
            wav16
        } else {
            FloatArray(KALDI_FRAME_LENGTH) { i -> if (i < wav16.size) wav16[i] else 0f }
        }
        val frames = 1 + (x.size - KALDI_FRAME_LENGTH) / KALDI_FRAME_SHIFT
        val out = FloatArray(frames * MEL_BINS)
        val frameBuf = DoubleArray(KALDI_FRAME_LENGTH)
        val re = DoubleArray(KALDI_N_FFT)
        val im = DoubleArray(KALDI_N_FFT)
        val power = DoubleArray(KALDI_N_FFT / 2 + 1)
        val binSums = DoubleArray(MEL_BINS)

        for (t in 0 until frames) {
            val start = t * KALDI_FRAME_SHIFT
            var mean = 0.0
            for (i in 0 until KALDI_FRAME_LENGTH) {
                val v = x[start + i].toDouble()
                frameBuf[i] = v
                mean += v
            }
            mean /= KALDI_FRAME_LENGTH.toDouble()
            for (i in 0 until KALDI_FRAME_LENGTH) {
                frameBuf[i] -= mean
            }
            // Pre-emphasis 0.97 (in reverse order so frameBuf[i - 1] is untouched)
            for (i in KALDI_FRAME_LENGTH - 1 downTo 1) {
                frameBuf[i] = frameBuf[i] - 0.97 * frameBuf[i - 1]
            }
            frameBuf[0] = frameBuf[0] - 0.97 * frameBuf[0]

            for (i in 0 until KALDI_FRAME_LENGTH) {
                re[i] = frameBuf[i] * poveyWindow400[i]
                im[i] = 0.0
            }
            for (i in KALDI_FRAME_LENGTH until KALDI_N_FFT) {
                re[i] = 0.0
                im[i] = 0.0
            }
            fftRadix2(re, im)
            for (k in 0..KALDI_N_FFT / 2) {
                power[k] = re[k] * re[k] + im[k] * im[k]
            }

            val rowOff = t * MEL_BINS
            for (m in 0 until MEL_BINS) {
                val weights = kaldiMelBank[m]
                var energy = 0.0
                for (k in 0 until KALDI_N_FFT / 2) {
                    val w = weights[k]
                    if (w != 0.0) energy += power[k] * w
                }
                val logE = ln(max(energy, FLOAT32_EPS))
                out[rowOff + m] = logE.toFloat()
                binSums[m] += logE
            }
        }

        // Mean-normalize along time axis (`f - f.mean(0, keepdims=True)`)
        val binMeans = FloatArray(MEL_BINS) { m -> (binSums[m] / frames.toDouble()).toFloat() }
        for (t in 0 until frames) {
            val rowOff = t * MEL_BINS
            for (m in 0 until MEL_BINS) {
                out[rowOff + m] -= binMeans[m]
            }
        }
        return out to frames
    }

    /**
     * `F.interpolate(mode='nearest')` of a 1D token sequence to length [targetLen].
     */
    fun nearestTokens(tokens: LongArray, targetLen: Int): LongArray {
        if (tokens.isEmpty() || targetLen <= 0) return LongArray(0)
        val t = tokens.size
        val scale = t.toFloat() / targetLen.toFloat()
        return LongArray(targetLen) { i ->
            val src = min(floor(i.toFloat() * scale).toInt(), t - 1).coerceAtLeast(0)
            tokens[src]
        }
    }

    /**
     * Cosine-squared overlap crossfade matching `pipeline.py:crossfade(a, b, overlap)`.
     */
    fun crossfade(prevTail: FloatArray, nextChunk: FloatArray, overlap: Int): FloatArray {
        if (overlap <= 0 || prevTail.isEmpty() || nextChunk.isEmpty()) return nextChunk
        val out = nextChunk.copyOf()
        val effectiveOverlap = min(overlap, min(prevTail.size, nextChunk.size))
        val tailStart = prevTail.size - min(overlap, prevTail.size)
        val denom = max(1, overlap - 1).toDouble()
        for (i in 0 until effectiveOverlap) {
            val angle = (PI / 2.0) * (i.toDouble() / denom)
            val fadeOut = cos(angle).let { it * it }.toFloat()
            val fadeIn = cos((PI / 2.0) - angle).let { it * it }.toFloat()
            out[i] = out[i] * fadeIn + prevTail[tailStart + i] * fadeOut
        }
        return out
    }

    /**
     * Cosine-warped Flow Matching schedule matching `pipeline.py`:
     * `ts = linspace(0, 1, steps+1); ts = ts - (cos(pi/2 * ts) - 1 + ts) = 1 - cos(pi/2 * ts)`.
     */
    fun cfmTimeSchedule(steps: Int): FloatArray {
        val clamped = steps.coerceIn(1, 100)
        return FloatArray(clamped + 1) { k ->
            val lin = k.toFloat() / clamped.toFloat()
            (1.0 - cos((PI / 2.0) * lin.toDouble())).toFloat()
        }
    }

    /**
     * Zero-mean, unit-variance waveform normalization for ASTRAL `content.onnx`.
     */
    fun normalizeWave(wav: FloatArray): FloatArray {
        if (wav.isEmpty()) return wav
        var sum = 0.0
        for (v in wav) sum += v.toDouble()
        val mean = sum / wav.size.toDouble()
        var varSum = 0.0
        for (v in wav) {
            val d = v.toDouble() - mean
            varSum += d * d
        }
        val invStd = (1.0 / sqrt(varSum / wav.size.toDouble() + 1e-7)).toFloat()
        val meanF = mean.toFloat()
        return FloatArray(wav.size) { i -> (wav[i] - meanF) * invStd }
    }

    /**
     * High-quality Hann-windowed sinc resampler (falls back to identity when `srcSr == dstSr`).
     */
    fun resampleSinc(input: FloatArray, srcSr: Int, dstSr: Int, halfWidth: Int = 8): FloatArray {
        if (srcSr == dstSr || srcSr <= 0 || dstSr <= 0 || input.isEmpty()) return input
        if (input.size < 4) {
            return GoogleTtsSeedVcEngine.resampleLinear(input, srcSr, dstSr)
        }
        val outLen = ((input.size.toLong() * dstSr) / srcSr).toInt().coerceAtLeast(1)
        val ratio = dstSr.toDouble() / srcSr.toDouble()
        val cutoff = min(1.0, ratio)
        val scale = if (ratio < 1.0) ratio else 1.0
        val effectiveHalf = if (ratio < 1.0) (halfWidth / ratio).toInt().coerceAtMost(24) else halfWidth
        val invRatio = srcSr.toDouble() / dstSr.toDouble()

        val out = FloatArray(outLen)
        for (i in 0 until outLen) {
            val center = i * invRatio
            val left = max(0, floor(center).toInt() - effectiveHalf + 1)
            val right = min(input.lastIndex, floor(center).toInt() + effectiveHalf)
            var acc = 0.0
            var wSum = 0.0
            for (j in left..right) {
                val dx = j - center
                val winArg = dx / effectiveHalf.toDouble()
                if (winArg <= -1.0 || winArg >= 1.0) continue
                val hann = 0.5 * (1.0 + cos(PI * winArg))
                val sincArg = PI * dx * cutoff
                val sinc = if (kotlin.math.abs(sincArg) < 1e-9) 1.0 else sin(sincArg) / sincArg
                val w = sinc * hann * scale
                acc += input[j] * w
                wSum += w
            }
            out[i] = if (wSum > 1e-9) (acc / wSum).toFloat() else input[center.toInt().coerceIn(0, input.lastIndex)]
        }
        return out
    }

    internal fun reflectPad(input: FloatArray, pad: Int): FloatArray {
        if (input.isEmpty()) return FloatArray(pad * 2)
        val n = input.size
        if (n == 1) return FloatArray(n + pad * 2) { input[0] }
        val period = 2 * (n - 1)
        fun reflectIndex(idx: Int): Int {
            var m = idx % period
            if (m < 0) m += period
            return if (m < n) m else period - m
        }
        return FloatArray(n + pad * 2) { i ->
            input[reflectIndex(i - pad)]
        }
    }

    /**
     * In-place Radix-2 Cooley-Tukey FFT. [re] and [im] length must be a power of 2.
     */
    internal fun fftRadix2(re: DoubleArray, im: DoubleArray) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val half = len shr 1
            val ang = -2.0 * PI / len.toDouble()
            val wStepRe = cos(ang)
            val wStepIm = sin(ang)
            var start = 0
            while (start < n) {
                var wRe = 1.0
                var wIm = 0.0
                for (k in 0 until half) {
                    val u = start + k
                    val v = u + half
                    val vRe = re[v] * wRe - im[v] * wIm
                    val vIm = re[v] * wIm + im[v] * wRe
                    re[v] = re[u] - vRe
                    im[v] = im[u] - vIm
                    re[u] += vRe
                    im[u] += vIm
                    val nextWRe = wRe * wStepRe - wIm * wStepIm
                    wIm = wRe * wStepIm + wIm * wStepRe
                    wRe = nextWRe
                }
                start += len
            }
            len = len shl 1
        }
    }
}
