package com.wearai.localtts.server.systemtts

import android.media.AudioFormat
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import android.speech.tts.Voice
import com.wearai.localtts.client.chunking.ChunkerConfig
import com.wearai.localtts.client.chunking.StreamingClauseChunker
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Android system [TextToSpeechService] allowing `local-tts-app` to be selected as the
 * device's preferred TTS engine in place of Google TTS (just like HayaiTTS).
 *
 * Delegates inference to [SharedTtsEngineHost] so:
 *  - Running `TtsForegroundService` engines are reused with zero extra RAM or reload.
 *  - When the WebSocket server is stopped, the configured local engine auto-loads on demand
 *    and stays warm until memory pressure (`onTrimMemory`) or optional idle timeout.
 */
class LocalTtsSystemService : TextToSpeechService() {

    @Volatile
    private var prefsOrNull: SystemTtsPreferences? = null

    @Volatile
    private var hostOrNull: SharedTtsEngineHost? = null

    @Volatile
    private var currentLanguage: Array<String> = arrayOf("jpn", "JPN", "")

    @Volatile
    private var activeCancelFlag: AtomicBoolean? = null

    @Volatile
    private var selectedClientVoiceId: String? = null

    private fun prefs(): SystemTtsPreferences =
        prefsOrNull ?: SystemTtsPreferences(applicationContext).also { prefsOrNull = it }

    private fun host(): SharedTtsEngineHost =
        hostOrNull ?: SharedTtsEngineHost.getInstance(applicationContext).also { hostOrNull = it }

    override fun onCreate() {
        // TextToSpeechService.onCreate() synchronously invokes onLoadLanguage(), so initialize
        // prefs and host BEFORE calling super.onCreate().
        prefs()
        host()
        super.onCreate()
    }

    override fun onDestroy() {
        activeCancelFlag?.set(true)
        activeCancelFlag = null
        super.onDestroy()
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        hostOrNull?.onTrimMemory(level)
    }

    private fun activeEngineIdForMetadata(): String {
        val stateId = hostOrNull?.state?.value?.activeEngineId.orEmpty()
        if (stateId.isNotBlank()) return stateId
        val p = prefs()
        return p.resolveEffectiveConfig()?.launchParams?.engineId
            ?: p.loadExplicitLaunchParams()?.engineId
            ?: IrodoriTtsOnnxEngine.ENGINE_ID
    }

    private fun isMultilingualRoutingEnabledForMetadata(): Boolean {
        val p = prefs()
        return p.resolveEffectiveConfig()?.launchParams?.multilingualRoutingEnabled
            ?: p.loadExplicitLaunchParams()?.multilingualRoutingEnabled
            ?: false
    }

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int {
        val engineId = activeEngineIdForMetadata()
        return SystemTtsLocaleVoiceMapper.checkLanguageAvailability(
            engineId = engineId,
            lang = lang,
            country = country,
            variant = variant,
            multilingualRoutingEnabled = isMultilingualRoutingEnabledForMetadata(),
        )
    }

    override fun onGetLanguage(): Array<String> = currentLanguage

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        val result = onIsLanguageAvailable(lang, country, variant)
        if (result >= TextToSpeech.LANG_AVAILABLE) {
            currentLanguage = arrayOf(
                lang.orEmpty().ifBlank { "jpn" },
                country.orEmpty(),
                variant.orEmpty(),
            )
        }
        return result
    }

    override fun onGetVoices(): List<Voice> {
        val descriptors = buildCurrentVoiceDescriptors()
        return descriptors.map { it.toAndroidVoice() }
    }

    override fun onGetDefaultVoiceNameFor(lang: String?, country: String?, variant: String?): String {
        val engineId = activeEngineIdForMetadata()
        val selectedVoice = prefs().resolvePersistedVoiceSelection(engineId).voiceId
        val descriptors = buildCurrentVoiceDescriptors(engineId)
        return SystemTtsLocaleVoiceMapper.resolveDefaultVoiceName(
            engineId = engineId,
            selectedVoiceId = selectedVoice,
            descriptors = descriptors,
            requestedLang = lang,
        )
    }

    override fun onIsValidVoiceName(voiceName: String?): Int {
        if (voiceName.isNullOrBlank()) return TextToSpeech.ERROR
        val engineId = activeEngineIdForMetadata()
        val decoded = SystemTtsLocaleVoiceMapper.decodeAndroidVoiceName(voiceName)
        if (decoded != null && decoded.first == engineId) {
            return TextToSpeech.SUCCESS
        }
        val descriptors = buildCurrentVoiceDescriptors(engineId)
        return if (descriptors.any { it.androidVoiceName == voiceName }) {
            TextToSpeech.SUCCESS
        } else {
            TextToSpeech.ERROR
        }
    }

    override fun onLoadVoice(voiceName: String?): Int {
        if (voiceName.isNullOrBlank()) return TextToSpeech.ERROR
        val engineId = activeEngineIdForMetadata()
        val decoded = SystemTtsLocaleVoiceMapper.decodeAndroidVoiceName(voiceName)
        if (decoded != null && decoded.first == engineId) {
            selectedClientVoiceId = decoded.second
            return TextToSpeech.SUCCESS
        }
        val descriptors = buildCurrentVoiceDescriptors(engineId)
        val matched = descriptors.firstOrNull { it.androidVoiceName == voiceName }
        if (matched != null) {
            selectedClientVoiceId = matched.voiceId
            return TextToSpeech.SUCCESS
        }
        return TextToSpeech.ERROR
    }

    override fun onStop() {
        activeCancelFlag?.set(true)
    }

    override fun onSynthesizeText(request: SynthesisRequest?, callback: SynthesisCallback?) {
        if (request == null || callback == null) return

        val rawText = request.charSequenceText?.toString().orEmpty().trim()
        if (rawText.isEmpty()) {
            callback.start(DEFAULT_FALLBACK_SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1)
            callback.done()
            return
        }

        val cancelFlag = AtomicBoolean(false)
        activeCancelFlag = cancelFlag

        val rawLang = request.language?.trim().orEmpty()
        val languageIso2 = if (rawLang.isEmpty() && isMultilingualRoutingEnabledForMetadata()) {
            "auto"
        } else {
            SystemTtsLocaleVoiceMapper.normalizeLanguageToIso2(rawLang)
        }
        val decodedVoice = SystemTtsLocaleVoiceMapper.decodeAndroidVoiceName(request.voiceName)
        val requestedVoiceId = decodedVoice?.second ?: selectedClientVoiceId ?: "default"
        val speechRateOverride = normalizeAndroidRateOrPitch(request.speechRate)
        val pitchOverride = normalizeAndroidRateOrPitch(request.pitch)

        val segments = splitTextForSystemTts(rawText)
        if (segments.isEmpty()) {
            callback.start(DEFAULT_FALLBACK_SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1)
            callback.done()
            return
        }

        val uttId = "sys-${UUID.randomUUID().toString().take(8)}"
        var callbackStarted = false
        var startedSampleRate = DEFAULT_FALLBACK_SAMPLE_RATE

        try {
            runBlocking {
                for ((segIndex, segmentText) in segments.withIndex()) {
                    if (cancelFlag.get()) break

                    val engineReq = EngineSynthesisRequest(
                        uttId = uttId,
                        segIndex = segIndex,
                        text = segmentText,
                        language = languageIso2,
                        voiceId = requestedVoiceId,
                        speechRate = speechRateOverride,
                        pitch = pitchOverride,
                    )

                    host().synthesize(engineReq, cancelFlag).collect { chunk ->
                        if (cancelFlag.get()) return@collect
                        if (chunk.pcmBytes.isEmpty()) return@collect

                        if (!callbackStarted) {
                            startedSampleRate = chunk.sampleRate.coerceAtLeast(8_000)
                            val startRc = callback.start(
                                startedSampleRate,
                                AudioFormat.ENCODING_PCM_16BIT,
                                1,
                            )
                            if (startRc != TextToSpeech.SUCCESS) {
                                cancelFlag.set(true)
                                return@collect
                            }
                            callbackStarted = true
                        }

                        val bytesToWrite = if (chunk.sampleRate == startedSampleRate) {
                            chunk.pcmBytes
                        } else {
                            resamplePcm16LeLinear(chunk.pcmBytes, chunk.sampleRate, startedSampleRate)
                        }

                        if (!writePcmInSlices(callback, bytesToWrite, cancelFlag)) {
                            cancelFlag.set(true)
                            return@collect
                        }
                    }
                }
            }

            if (cancelFlag.get()) {
                if (callbackStarted) {
                    callback.done()
                }
                return
            }

            if (!callbackStarted) {
                callback.start(DEFAULT_FALLBACK_SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1)
            }
            callback.done()
        } catch (_: CancellationException) {
            if (callbackStarted) {
                runCatching { callback.done() }
            }
        } catch (_: SystemTtsModelMissingException) {
            callback.error(TextToSpeech.ERROR_NOT_INSTALLED_YET)
        } catch (_: Throwable) {
            if (cancelFlag.get()) {
                if (callbackStarted) {
                    runCatching { callback.done() }
                }
            } else {
                callback.error(TextToSpeech.ERROR_SYNTHESIS)
            }
        } finally {
            if (activeCancelFlag === cancelFlag) {
                activeCancelFlag = null
            }
        }
    }

    private fun buildCurrentVoiceDescriptors(engineId: String = activeEngineIdForMetadata()): List<SystemVoiceDescriptor> {
        val p = prefs()
        val modelDir = AutoDetectEngineSelector.resolveModelDir(engineId, p.modelsRootDirs())
        val options = SystemTtsLocaleVoiceMapper.listVoiceOptionsForEngine(
            engineId = engineId,
            modelDir = modelDir,
            voiceDirs = p.voiceDirs(),
            systemGuideVoices = emptyList(),
        )
        return SystemTtsLocaleVoiceMapper.buildVoiceDescriptors(engineId, options)
    }

    private fun writePcmInSlices(
        callback: SynthesisCallback,
        pcmBytes: ByteArray,
        cancelFlag: AtomicBoolean,
    ): Boolean {
        if (pcmBytes.isEmpty()) return true
        val rawMax = runCatching { callback.maxBufferSize }.getOrDefault(DEFAULT_MAX_BUFFER_BYTES)
        val maxSlice = (rawMax.coerceAtLeast(1024) / 2) * 2
        var offset = 0
        while (offset < pcmBytes.size) {
            if (cancelFlag.get()) return false
            val remaining = pcmBytes.size - offset
            val len = remaining.coerceAtMost(maxSlice)
            val rc = callback.audioAvailable(pcmBytes, offset, len)
            if (rc != TextToSpeech.SUCCESS) {
                return false
            }
            offset += len
        }
        return true
    }

    companion object {
        private const val DEFAULT_FALLBACK_SAMPLE_RATE = 24_000
        private const val DEFAULT_MAX_BUFFER_BYTES = 8_192
        private const val SHORT_TEXT_THRESHOLD_CHARS = 60

        /**
         * Converts Android's integer percentage rate/pitch (`100` = 1.0x) into a nullable float
         * override. Returns `null` when effectively 1.0x so the engine uses its own configured default.
         */
        internal fun normalizeAndroidRateOrPitch(percentValue: Int): Float? {
            if (percentValue <= 0) return null
            val ratio = percentValue / 100.0f
            return if (abs(ratio - 1.0f) < 0.02f) null else ratio.coerceIn(0.5f, 2.0f)
        }

        /**
         * Splits long utterances into natural sentences/clauses so neural TTS models do not hit
         * frame limits and deliver low TTFA, while keeping short single-clause utterances intact.
         */
        internal fun splitTextForSystemTts(rawText: String): List<String> {
            val cleaned = rawText.trim()
            if (cleaned.isEmpty()) return emptyList()
            val hasMultiLineOrSentenceBreak = cleaned.contains('\n') ||
                cleaned.count { it == '。' || it == '！' || it == '？' || it == '!' || it == '?' } >= 2
            if (cleaned.length <= SHORT_TEXT_THRESHOLD_CHARS && !hasMultiLineOrSentenceBreak) {
                return listOf(cleaned)
            }
            val chunker = StreamingClauseChunker(
                ChunkerConfig(
                    firstClauseMinChars = 16,
                    firstClauseMaxChars = 48,
                    subsequentSoftLimitChars = 64,
                    hardLimitChars = 120,
                    minTerminatorChars = 4,
                ),
            )
            val segments = ArrayList<String>()
            segments.addAll(chunker.push(cleaned))
            chunker.flush()?.let { segments.add(it) }
            return segments.ifEmpty { listOf(cleaned) }
        }

        /**
         * Defensive linear PCM16LE mono resampler used only if a subsequent segment ever emits
         * at a different sample rate than `callback.start(startedSampleRate, ...)`.
         */
        internal fun resamplePcm16LeLinear(
            srcBytes: ByteArray,
            srcRate: Int,
            dstRate: Int,
        ): ByteArray {
            if (srcRate <= 0 || dstRate <= 0 || srcRate == dstRate || srcBytes.size < 2) {
                return srcBytes
            }
            val srcSamples = srcBytes.size / 2
            val dstSamples = ((srcSamples.toLong() * dstRate) / srcRate).toInt().coerceAtLeast(1)
            val inBuf = ByteBuffer.wrap(srcBytes).order(ByteOrder.LITTLE_ENDIAN)
            val src = ShortArray(srcSamples) { inBuf.short }
            val outBytes = ByteArray(dstSamples * 2)
            val outBuf = ByteBuffer.wrap(outBytes).order(ByteOrder.LITTLE_ENDIAN)
            val ratio = srcRate.toDouble() / dstRate.toDouble()
            for (i in 0 until dstSamples) {
                val pos = i * ratio
                val idx0 = pos.toInt().coerceIn(0, srcSamples - 1)
                val idx1 = (idx0 + 1).coerceAtMost(srcSamples - 1)
                val frac = pos - idx0
                val sample = src[idx0] * (1.0 - frac) + src[idx1] * frac
                outBuf.putShort(sample.roundToInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort())
            }
            return outBytes
        }
    }
}
