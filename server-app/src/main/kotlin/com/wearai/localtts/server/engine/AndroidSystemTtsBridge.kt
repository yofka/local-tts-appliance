package com.wearai.localtts.server.engine

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.os.Build
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.EngineVoiceOption
import com.wearai.localtts.server.voice.VoiceSourceKind
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean

data class GuideAudioChunk(
    val sampleRate: Int,
    val channelCount: Int,
    val pcm16Le: ByteArray,
)

/**
 * Abstraction for Stage 1 guide-speech generation so [GoogleTtsSeedVcEngine] can be
 * unit-tested on JVM without Android framework bindings.
 */
interface GuideTtsSource {
    val engineInfo: String
    suspend fun initialize()
    fun listAvailableVoices(): List<EngineVoiceOption> = emptyList()

    fun synthesizeChunks(
        utteranceId: String,
        text: String,
        languageTag: String,
        cancelFlag: AtomicBoolean,
    ): Flow<GuideAudioChunk>

    fun synthesizeChunks(
        utteranceId: String,
        text: String,
        languageTag: String,
        cancelFlag: AtomicBoolean,
        voiceName: String?,
        speechRate: Float = 1.0f,
        pitch: Float = 1.0f,
    ): Flow<GuideAudioChunk> = synthesizeChunks(utteranceId, text, languageTag, cancelFlag)

    suspend fun release()
}

/**
 * Stage 1 guide TTS using Android's OS system default TextToSpeech engine
 * (e.g. Google Speech Services selected in Android Settings).
 *
 * Captures raw PCM directly in memory via [UtteranceProgressListener.onAudioAvailable]
 * while sinking [TextToSpeech.synthesizeToFile] into `/dev/null` to avoid flash I/O.
 */
class AndroidSystemTtsSource(
    private val context: Context,
) : GuideTtsSource {

    private data class ActiveCapture(
        val cancelFlag: AtomicBoolean,
        val onChunk: (GuideAudioChunk) -> Unit,
        val onDone: () -> Unit,
        val onError: (Throwable) -> Unit,
        @Volatile var sampleRate: Int = 24_000,
        @Volatile var channelCount: Int = 1,
    )

    private val synthesisMutex = Mutex()
    private val captures = ConcurrentHashMap<String, ActiveCapture>()

    @Volatile
    private var tts: TextToSpeech? = null

    @Volatile
    private var _engineInfo: String = "AndroidDefaultTTS(uninitialized)"
    override val engineInfo: String
        get() = _engineInfo

    override suspend fun initialize() = withContext(Dispatchers.Main.immediate) {
        if (tts != null) return@withContext
        val externalPkg = resolveExternalTtsEnginePackage(context)
            ?: throw IllegalStateException(
                "外部のベースTTSエンジン (Google 音声合成等) が見つかりません。本アプリ自身への自己再帰を防ぐため起動を中止しました。",
            )
        val ready = CompletableDeferred<Int>()
        lateinit var instance: TextToSpeech
        instance = TextToSpeech(
            context.applicationContext,
            { status -> ready.complete(status) },
            externalPkg,
        )
        val status = ready.await()
        if (status != TextToSpeech.SUCCESS) {
            runCatching { instance.shutdown() }
            throw IllegalStateException("External Android TextToSpeech ($externalPkg) failed to initialize (status=$status)")
        }

        instance.setOnUtteranceProgressListener(
            object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) = Unit

                override fun onBeginSynthesis(
                    utteranceId: String?,
                    sampleRateInHz: Int,
                    audioFormat: Int,
                    channelCount: Int,
                ) {
                    val cap = utteranceId?.let { captures[it] } ?: return
                    if (audioFormat != AudioFormat.ENCODING_PCM_16BIT) {
                        cap.onError(
                            IllegalStateException("Unsupported Android TTS audioFormat=$audioFormat (expected PCM16)"),
                        )
                        return
                    }
                    cap.sampleRate = sampleRateInHz.coerceAtLeast(8_000)
                    cap.channelCount = channelCount.coerceAtLeast(1)
                }

                override fun onAudioAvailable(utteranceId: String?, audio: ByteArray?) {
                    val cap = utteranceId?.let { captures[it] } ?: return
                    if (cap.cancelFlag.get()) {
                        runCatching { instance.stop() }
                        return
                    }
                    if (audio != null && audio.isNotEmpty()) {
                        cap.onChunk(
                            GuideAudioChunk(
                                sampleRate = cap.sampleRate,
                                channelCount = cap.channelCount,
                                pcm16Le = audio.copyOf(),
                            ),
                        )
                    }
                }

                override fun onDone(utteranceId: String?) {
                    val cap = utteranceId?.let { captures.remove(it) } ?: return
                    cap.onDone()
                }

                @Deprecated("Deprecated in Android SDK")
                override fun onError(utteranceId: String?) {
                    val cap = utteranceId?.let { captures.remove(it) } ?: return
                    cap.onError(IllegalStateException("Android TTS synthesis error for $utteranceId"))
                }

                override fun onError(utteranceId: String?, errorCode: Int) {
                    val cap = utteranceId?.let { captures.remove(it) } ?: return
                    cap.onError(IllegalStateException("Android TTS synthesis error=$errorCode for $utteranceId"))
                }

                override fun onStop(utteranceId: String?, interrupted: Boolean) {
                    val cap = utteranceId?.let { captures.remove(it) } ?: return
                    cap.onDone()
                }
            },
        )

        tts = instance
        _engineInfo = "AndroidExternalTTS($externalPkg)"
    }

    override fun listAvailableVoices(): List<EngineVoiceOption> {
        val instance = tts ?: return emptyList()
        return extractVoiceOptions(instance)
    }

    override fun synthesizeChunks(
        utteranceId: String,
        text: String,
        languageTag: String,
        cancelFlag: AtomicBoolean,
    ): Flow<GuideAudioChunk> = synthesizeChunks(
        utteranceId = utteranceId,
        text = text,
        languageTag = languageTag,
        cancelFlag = cancelFlag,
        voiceName = null,
        speechRate = 1.0f,
        pitch = 1.0f,
    )

    override fun synthesizeChunks(
        utteranceId: String,
        text: String,
        languageTag: String,
        cancelFlag: AtomicBoolean,
        voiceName: String?,
        speechRate: Float,
        pitch: Float,
    ): Flow<GuideAudioChunk> = callbackFlow {
        val instance = checkNotNull(tts) { "AndroidSystemTtsSource is not initialized" }
        if (cancelFlag.get()) {
            close()
            return@callbackFlow
        }

        val devNullPfd: ParcelFileDescriptor? = runCatching {
            ParcelFileDescriptor.open(File("/dev/null"), ParcelFileDescriptor.MODE_WRITE_ONLY)
        }.getOrNull()

        val doneSignal = CompletableDeferred<Unit>()
        var completedNormally = false
        val capture = ActiveCapture(
            cancelFlag = cancelFlag,
            onChunk = { chunk ->
                if (!cancelFlag.get()) {
                    trySend(chunk)
                }
            },
            onDone = {
                doneSignal.complete(Unit)
            },
            onError = { err ->
                doneSignal.completeExceptionally(err)
            },
        )

        try {
            synthesisMutex.withLock {
                if (cancelFlag.get()) {
                    close()
                    return@withLock
                }
                instance.setSpeechRate(speechRate.coerceIn(0.5f, 2.0f))
                instance.setPitch(pitch.coerceIn(0.5f, 2.0f))
                val useNetworkVoice = selectVoice(instance, languageTag, voiceName)
                captures[utteranceId] = capture

                val params = Bundle().apply {
                    putString(TextToSpeech.Engine.KEY_PARAM_UTTERANCE_ID, utteranceId)
                    putString(
                        TextToSpeech.Engine.KEY_FEATURE_NETWORK_SYNTHESIS,
                        if (useNetworkVoice) "true" else "false",
                    )
                }

                val rc = if (devNullPfd != null) {
                    instance.synthesizeToFile(text, params, devNullPfd, utteranceId)
                } else {
                    val tempSink = File(context.cacheDir, "tts_sink_$utteranceId.wav")
                    instance.synthesizeToFile(text, params, tempSink, utteranceId).also {
                        tempSink.deleteOnExit()
                    }
                }
                if (rc != TextToSpeech.SUCCESS) {
                    captures.remove(utteranceId)
                    close(IllegalStateException("TextToSpeech.synthesizeToFile failed (rc=$rc)"))
                    return@withLock
                }

                doneSignal.await()
                completedNormally = true
                close()
            }
        } catch (t: Throwable) {
            captures.remove(utteranceId)
            if (!cancelFlag.get()) {
                close(t)
            } else {
                close()
            }
        } finally {
            runCatching { devNullPfd?.close() }
        }

        awaitClose {
            captures.remove(utteranceId)
            if (!completedNormally) {
                runCatching { instance.stop() }
            }
        }
    }

    private fun selectVoice(
        instance: TextToSpeech,
        languageTag: String,
        preferredVoiceName: String?,
    ): Boolean {
        val voices = runCatching { instance.voices }.getOrNull().orEmpty()
        val hasExplicitLang = languageTag.isNotBlank() && !languageTag.equals("auto", ignoreCase = true)
        val locale = resolveLocaleForLanguageTag(languageTag)
        val trimmedVoice = preferredVoiceName?.trim().orEmpty()
        if (
            trimmedVoice.isNotEmpty() &&
            !trimmedVoice.equals("default", ignoreCase = true) &&
            !trimmedVoice.equals(EngineVoiceCatalog.AUTO_VOICE_ID, ignoreCase = true)
        ) {
            val matched = voices.firstOrNull { it.name.equals(trimmedVoice, ignoreCase = true) }
            if (matched != null) {
                val matchesRequestedLang = !hasExplicitLang ||
                    matched.locale?.language.equals(locale.language, ignoreCase = true)
                if (matchesRequestedLang) {
                    instance.voice = matched
                    return matched.isNetworkConnectionRequired
                }
            }
        }
        val offlineVoice = voices
            .filter { v ->
                v.locale?.language.equals(locale.language, ignoreCase = true) && !v.isNetworkConnectionRequired
            }
            .maxByOrNull { it.quality }
        if (offlineVoice != null) {
            instance.voice = offlineVoice
        } else {
            instance.language = locale
        }
        return false
    }

    override suspend fun release() = withContext(Dispatchers.Main.immediate) {
        captures.clear()
        val instance = tts
        tts = null
        if (instance != null) {
            runCatching { instance.stop() }
            runCatching { instance.shutdown() }
        }
        _engineInfo = "AndroidDefaultTTS(released)"
    }

    companion object {
        const val GOOGLE_TTS_PACKAGE = "com.google.android.tts"

        internal fun resolveLocaleForLanguageTag(languageTag: String): Locale {
            val normalized = languageTag.trim().lowercase(Locale.ROOT).replace('_', '-')
            return when (normalized) {
                "en-gb", "british english" -> Locale.UK
                "en", "en-us", "english", "eng" -> Locale.US
                "es", "es-es", "spanish", "spa" -> Locale("es", "ES")
                "es-mx", "es-419" -> Locale("es", "MX")
                "fr", "fr-fr", "french", "fra" -> Locale.FRANCE
                "de", "de-de", "german", "deu" -> Locale.GERMANY
                "it", "it-it", "italian", "ita" -> Locale.ITALY
                "pt", "pt-br", "portuguese", "por" -> Locale("pt", "BR")
                "zh", "zh-cn", "chinese", "zho" -> Locale.SIMPLIFIED_CHINESE
                "ko", "ko-kr", "korean", "kor" -> Locale.KOREA
                else -> when (normalized.substringBefore('-')) {
                    "en" -> Locale.US
                    "es" -> Locale("es", "ES")
                    "fr" -> Locale.FRANCE
                    "de" -> Locale.GERMANY
                    "it" -> Locale.ITALY
                    "pt" -> Locale("pt", "BR")
                    "zh" -> Locale.SIMPLIFIED_CHINESE
                    "ko" -> Locale.KOREA
                    else -> Locale.JAPAN
                }
            }
        }

        /**
         * Pure-Kotlin selector that excludes [selfPackage] to prevent infinite recursion
         * when this app is configured as Android's preferred TTS engine, prioritizing
         * Google Speech Services (`com.google.android.tts`) over other external engines.
         */
        fun selectExternalEnginePackage(
            installedPackages: List<String>,
            selfPackage: String,
        ): String? {
            val candidates = installedPackages
                .map { it.trim() }
                .filter { it.isNotEmpty() && it != selfPackage }
                .distinct()
            if (candidates.isEmpty()) return null
            return candidates.firstOrNull { it == GOOGLE_TTS_PACKAGE } ?: candidates.first()
        }

        /**
         * Discovers all installed Android TTS service packages and returns a non-self
         * external engine package (preferring `com.google.android.tts`).
         */
        fun resolveExternalTtsEnginePackage(context: Context): String? {
            val intent = Intent(TextToSpeech.Engine.INTENT_ACTION_TTS_SERVICE)
            val resolved = runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    context.packageManager.queryIntentServices(
                        intent,
                        PackageManager.ResolveInfoFlags.of(0L),
                    )
                } else {
                    @Suppress("DEPRECATION")
                    context.packageManager.queryIntentServices(intent, 0)
                }
            }.getOrNull().orEmpty()
            val packages = resolved.mapNotNull { it.serviceInfo?.packageName }
            return selectExternalEnginePackage(packages, context.packageName)
        }

        internal fun toEngineVoiceOption(voice: Voice): EngineVoiceOption {
            val localeTag = voice.locale?.toLanguageTag().orEmpty()
            val lang = voice.locale?.language?.lowercase(Locale.ROOT).orEmpty().ifBlank { "ja" }
            val isNetwork = voice.isNetworkConnectionRequired
            val qualityLabel = when {
                voice.quality >= Voice.QUALITY_VERY_HIGH -> "最高音質"
                voice.quality >= Voice.QUALITY_HIGH -> "高音質"
                voice.quality >= Voice.QUALITY_NORMAL -> "標準"
                else -> "軽量"
            }
            return EngineVoiceOption(
                id = voice.name,
                displayName = EngineVoiceCatalog.formatAndroidVoiceDisplayName(
                    voiceName = voice.name,
                    localeTag = localeTag,
                    isNetwork = isNetwork,
                ),
                language = lang,
                locale = localeTag,
                description = "${voice.name} ($localeTag / $qualityLabel / ${if (isNetwork) "ネットワーク" else "オフライン"})",
                kind = VoiceSourceKind.SYSTEM_TTS,
                isInstalled = true,
                isOffline = !isNetwork,
            )
        }

        internal fun extractVoiceOptions(instance: TextToSpeech): List<EngineVoiceOption> {
            val voices = runCatching { instance.voices }.getOrNull().orEmpty()
            return voices
                .filter { v -> v.name.isNotBlank() && !v.features.orEmpty().contains("notInstalled") }
                .map { toEngineVoiceOption(it) }
        }

        /**
         * Enumerates all installed voices from an external non-self Android TextToSpeech engine
         * (preferring `com.google.android.tts`) so the UI can display every Google/system voice
         * even when this app is set as the OS preferred TTS engine.
         */
        suspend fun enumerateSystemVoices(context: Context): List<EngineVoiceOption> =
            withContext(Dispatchers.Main.immediate) {
                val externalPkg = resolveExternalTtsEnginePackage(context) ?: return@withContext emptyList()
                val ready = CompletableDeferred<Int>()
                lateinit var instance: TextToSpeech
                instance = TextToSpeech(
                    context.applicationContext,
                    { status -> ready.complete(status) },
                    externalPkg,
                )
                try {
                    val status = ready.await()
                    if (status != TextToSpeech.SUCCESS) return@withContext emptyList()
                    extractVoiceOptions(instance)
                } catch (_: Throwable) {
                    emptyList()
                } finally {
                    runCatching { instance.shutdown() }
                }
            }
    }
}
