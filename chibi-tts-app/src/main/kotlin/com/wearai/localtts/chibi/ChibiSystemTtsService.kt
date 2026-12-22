package com.wearai.localtts.chibi

import android.content.Intent
import android.media.AudioFormat
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import android.speech.tts.Voice
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.min

/**
 * Ultra-minimal Android system [TextToSpeechService] dedicated exclusively to `chibi-tts` + `chibi-yomi`.
 * Runs in the lean default process (`com.wearai.localtts.chibi`), isolated from the `:ui` settings process.
 */
class ChibiSystemTtsService : TextToSpeechService() {

    @Volatile
    private var prefsOrNull: ChibiPrefs? = null

    @Volatile
    private var hostOrNull: ChibiEngineHost? = null

    @Volatile
    private var currentLanguage: Array<String> = arrayOf("jpn", "JPN", "")

    @Volatile
    private var selectedClientVoice: String? = null

    @Volatile
    private var activeCancelFlag: AtomicBoolean? = null

    private fun prefs(): ChibiPrefs =
        prefsOrNull ?: ChibiPrefs(applicationContext).also { prefsOrNull = it }

    private fun host(): ChibiEngineHost =
        hostOrNull ?: ChibiEngineHost.getInstance(applicationContext).also { hostOrNull = it }

    override fun onCreate() {
        // TextToSpeechService.onCreate() synchronously invokes onLoadLanguage(); initialize first.
        prefs()
        host().publishStatus()
        super.onCreate()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_UNLOAD_NOW) {
            host().unloadNowAsync()
            stopSelfResult(startId)
            return START_NOT_STICKY
        }
        return super.onStartCommand(intent, flags, startId)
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

    private fun discoveredVoices(): List<String> {
        val live = hostOrNull?.availableVoices
        if (!live.isNullOrEmpty()) return live
        return prefs().loadStatus().availableVoices.ifEmpty { ChibiConfig.BUILTIN_VOICES }
    }

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int =
        checkLanguageAvailability(lang, country)

    override fun onGetLanguage(): Array<String> = currentLanguage

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        val rc = onIsLanguageAvailable(lang, country, variant)
        if (rc >= TextToSpeech.LANG_AVAILABLE) {
            currentLanguage = arrayOf(
                lang.orEmpty().ifBlank { "jpn" },
                country.orEmpty().ifBlank { "JPN" },
                variant.orEmpty(),
            )
        }
        return rc
    }

    override fun onGetVoices(): List<Voice> =
        discoveredVoices().map { id ->
            Voice(
                encodeVoiceName(id),
                Locale.JAPAN,
                Voice.QUALITY_HIGH,
                Voice.LATENCY_LOW,
                false,
                emptySet(),
            )
        }

    override fun onGetDefaultVoiceNameFor(lang: String?, country: String?, variant: String?): String =
        encodeVoiceName(prefs().load().voiceId)

    override fun onIsValidVoiceName(voiceName: String?): Int {
        val id = decodeVoiceName(voiceName) ?: return TextToSpeech.ERROR
        return if (id in discoveredVoices()) TextToSpeech.SUCCESS else TextToSpeech.ERROR
    }

    override fun onLoadVoice(voiceName: String?): Int {
        val id = decodeVoiceName(voiceName) ?: return TextToSpeech.ERROR
        selectedClientVoice = id
        return TextToSpeech.SUCCESS
    }

    override fun onStop() {
        activeCancelFlag?.set(true)
    }

    override fun onSynthesizeText(request: SynthesisRequest?, callback: SynthesisCallback?) {
        if (request == null || callback == null) return
        val text = request.charSequenceText?.toString().orEmpty().trim()
        if (text.isEmpty()) {
            callback.start(DEFAULT_SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1)
            callback.done()
            return
        }

        val cancelFlag = AtomicBoolean(false)
        activeCancelFlag = cancelFlag
        val cfg = prefs().load()
        val voiceOverride = decodeVoiceName(request.voiceName) ?: selectedClientVoice
        val rateMultiplier = mapAndroidSpeechRate(request.speechRate)

        var started = false
        try {
            runBlocking {
                host().synthesize(
                    text = text,
                    voiceOverride = voiceOverride,
                    rateMultiplier = rateMultiplier,
                    config = cfg,
                    cancelFlag = cancelFlag,
                ) { seg ->
                    if (cancelFlag.get()) return@synthesize false
                    if (!started) {
                        val rc = callback.start(seg.sampleRate, AudioFormat.ENCODING_PCM_16BIT, 1)
                        if (rc != TextToSpeech.SUCCESS) {
                            cancelFlag.set(true)
                            return@synthesize false
                        }
                        started = true
                    }
                    writePcmSlices(callback, seg.pcm16Le, cancelFlag)
                }
            }
            if (cancelFlag.get()) {
                if (started) callback.done()
                return
            }
            if (!started) {
                callback.start(DEFAULT_SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1)
            }
            callback.done()
        } catch (_: CancellationException) {
            if (started) runCatching { callback.done() }
        } catch (e: ChibiModelMissingException) {
            android.util.Log.w("ChibiSystemTts", "Model missing: ${e.message}")
            host().recordError(e)
            callback.error(TextToSpeech.ERROR_NOT_INSTALLED_YET)
        } catch (t: Throwable) {
            android.util.Log.e("ChibiSystemTts", "Synthesis failed", t)
            host().recordError(t)
            if (!cancelFlag.get()) {
                callback.error(TextToSpeech.ERROR_SYNTHESIS)
            } else if (started) {
                runCatching { callback.done() }
            }
        } finally {
            if (activeCancelFlag === cancelFlag) {
                activeCancelFlag = null
            }
        }
    }

    private fun writePcmSlices(
        callback: SynthesisCallback,
        pcm: ByteArray,
        cancelFlag: AtomicBoolean,
    ): Boolean {
        val maxBuf = callback.maxBufferSize.coerceAtLeast(1024).let { it - (it and 1) }
        var offset = 0
        while (offset < pcm.size) {
            if (cancelFlag.get()) return false
            val len = min(maxBuf, pcm.size - offset)
            val rc = callback.audioAvailable(pcm, offset, len)
            if (rc != TextToSpeech.SUCCESS) return false
            offset += len
        }
        return true
    }

    companion object {
        const val DEFAULT_SAMPLE_RATE = 24_000
        const val ACTION_UNLOAD_NOW = "com.wearai.localtts.chibi.ACTION_UNLOAD_NOW"
        private const val VOICE_PREFIX = "chibi-ja-"

        fun encodeVoiceName(voiceId: String): String = "$VOICE_PREFIX${voiceId.trim().lowercase(Locale.ROOT)}"

        fun decodeVoiceName(androidVoiceName: String?): String? {
            val raw = androidVoiceName?.trim().orEmpty()
            if (raw.isEmpty()) return null
            return if (raw.startsWith(VOICE_PREFIX, ignoreCase = true)) {
                raw.substring(VOICE_PREFIX.length).lowercase(Locale.ROOT).takeIf { it.isNotEmpty() }
            } else {
                raw.lowercase(Locale.ROOT)
            }
        }

        fun checkLanguageAvailability(lang: String?, country: String?): Int {
            val l = lang?.trim()?.lowercase(Locale.ROOT).orEmpty()
            if (l != "ja" && l != "jpn") {
                return TextToSpeech.LANG_NOT_SUPPORTED
            }
            val c = country?.trim()?.uppercase(Locale.ROOT).orEmpty()
            return if (c == "JP" || c == "JPN") {
                TextToSpeech.LANG_COUNTRY_AVAILABLE
            } else {
                TextToSpeech.LANG_AVAILABLE
            }
        }

        fun mapAndroidSpeechRate(androidRate: Int): Float {
            if (androidRate <= 0) return 1.0f
            return (androidRate / 100.0f).coerceIn(0.5f, 1.8f)
        }
    }
}
