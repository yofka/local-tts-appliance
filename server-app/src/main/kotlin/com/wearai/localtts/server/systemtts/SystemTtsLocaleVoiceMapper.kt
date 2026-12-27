package com.wearai.localtts.server.systemtts

import android.speech.tts.TextToSpeech
import android.speech.tts.Voice
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.Qwen3TtsMnnEngine
import com.wearai.localtts.server.engine.RemoteIrodoriServerEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.EngineVoiceOption
import java.io.File
import java.util.Locale

data class SystemVoiceDescriptor(
    val androidVoiceName: String,
    val engineId: String,
    val voiceId: String,
    val locale: Locale,
    val quality: Int,
    val latency: Int,
    val requiresNetwork: Boolean,
    val features: Set<String> = emptySet(),
) {
    fun toAndroidVoice(): Voice = Voice(
        androidVoiceName,
        locale,
        quality,
        latency,
        requiresNetwork,
        features,
    )
}

/**
 * Pure-Kotlin bidirectional mapper between Android [android.speech.tts.TextToSpeechService]
 * ISO 639-2 / ISO 3166-1 alpha-3 locale codes (`jpn`/`JPN`, `eng`/`USA`) and `local-tts-app`
 * engine language codes & voice IDs.
 */
object SystemTtsLocaleVoiceMapper {

    private const val VOICE_NAME_PREFIX = "localtts"
    private const val VOICE_NAME_SEP = "::"

    private val iso3ToIso2Map = mapOf(
        "jpn" to "ja",
        "eng" to "en",
        "zho" to "zh",
        "chi" to "zh",
        "kor" to "ko",
        "fra" to "fr",
        "fre" to "fr",
        "deu" to "de",
        "ger" to "de",
        "spa" to "es",
        "por" to "pt",
        "ita" to "it",
        "ara" to "ar",
        "dan" to "da",
        "ell" to "el",
        "gre" to "el",
        "fin" to "fi",
        "heb" to "he",
        "nld" to "nl",
        "dut" to "nl",
        "pol" to "pl",
        "swe" to "sv",
        "tur" to "tr",
    )

    private val iso2ToIso3Map = mapOf(
        "ja" to "jpn",
        "en" to "eng",
        "zh" to "zho",
        "ko" to "kor",
        "fr" to "fra",
        "de" to "deu",
        "es" to "spa",
        "pt" to "por",
        "it" to "ita",
        "ar" to "ara",
        "da" to "dan",
        "el" to "ell",
        "fi" to "fin",
        "he" to "heb",
        "nl" to "nld",
        "pl" to "pol",
        "sv" to "swe",
        "tr" to "tur",
    )

    private val iso3CountryToIso2Map = mapOf(
        "JPN" to "JP",
        "USA" to "US",
        "GBR" to "GB",
        "CHN" to "CN",
        "TWN" to "TW",
        "KOR" to "KR",
        "FRA" to "FR",
        "DEU" to "DE",
        "ESP" to "ES",
    )

    fun normalizeLanguageToIso2(rawLang: String?): String {
        val cleaned = rawLang?.trim()?.lowercase(Locale.ROOT).orEmpty()
        if (cleaned.isEmpty()) return "ja"
        val primary = cleaned.substringBefore('-').substringBefore('_')
        return iso3ToIso2Map[primary] ?: primary
    }

    fun normalizeCountryToIso2(rawCountry: String?): String {
        val cleaned = rawCountry?.trim()?.uppercase(Locale.ROOT).orEmpty()
        if (cleaned.isEmpty()) return ""
        return iso3CountryToIso2Map[cleaned] ?: cleaned.take(2)
    }

    fun toIso3Language(iso2Lang: String): String =
        iso2ToIso3Map[normalizeLanguageToIso2(iso2Lang)] ?: "jpn"

    fun defaultLocaleForLanguage(iso2Lang: String): Locale = when (normalizeLanguageToIso2(iso2Lang)) {
        "ja" -> Locale.JAPAN
        "en" -> Locale.US
        "zh" -> Locale.SIMPLIFIED_CHINESE
        "ko" -> Locale.KOREA
        "fr" -> Locale.FRANCE
        "de" -> Locale.GERMANY
        "es" -> Locale("es", "ES")
        else -> Locale.JAPAN
    }

    fun supportedLanguagesForEngine(engineId: String): Set<String> = when (engineId) {
        IrodoriTtsOnnxEngine.ENGINE_ID,
        IrodoriCpuNativeEngine.ENGINE_ID,
        RemoteIrodoriServerEngine.ENGINE_ID,
        ChibiTtsEngine.ENGINE_ID,
        SerifuTtsEngine.ENGINE_ID,
        -> setOf("ja")
        PhononTtsEngine.ENGINE_ID -> setOf("ja", "en")
        NeuTtsMiniEngine.ENGINE_ID -> setOf("ja", "en", "zh", "ko", "fr", "de", "es", "pt", "it")
        PokkaTtsEngine.ENGINE_ID -> PokkaTtsEngine.SUPPORTED_LANGUAGES - "auto"
        Lfm3AudioGgufEngine.ENGINE_ID -> setOf(
            "ja", "en", "zh", "ko", "fr", "de", "es", "it", "pt",
            "ar", "da", "el", "fi", "he", "nl", "pl", "sv", "tr",
        )
        GoogleTtsSeedVcEngine.ENGINE_ID -> setOf("ja", "en", "zh", "ko", "fr", "de", "es")
        "qwen3-tts-mnn", "mock-pcm" -> setOf("ja", "en", "zh", "ko")
        Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID -> setOf("ja")
        else -> setOf("ja")
    }

    fun checkLanguageAvailability(
        engineId: String,
        lang: String?,
        country: String?,
        variant: String? = null,
        multilingualRoutingEnabled: Boolean = false,
    ): Int {
        val iso2 = normalizeLanguageToIso2(lang)
        val supported = if (multilingualRoutingEnabled) {
            supportedLanguagesForEngine(engineId) + setOf("ja", "en", "es")
        } else {
            supportedLanguagesForEngine(engineId)
        }
        if (iso2 !in supported) {
            return TextToSpeech.LANG_NOT_SUPPORTED
        }
        val country2 = normalizeCountryToIso2(country)
        if (country2.isEmpty()) {
            return TextToSpeech.LANG_AVAILABLE
        }
        val expectedCountry = defaultLocaleForLanguage(iso2).country
        val countryMatches = country2.equals(expectedCountry, ignoreCase = true) ||
            (iso2 == "en" && country2 in setOf("US", "GB", "AU", "CA"))
        return if (countryMatches) {
            if (!variant.isNullOrBlank()) TextToSpeech.LANG_COUNTRY_VAR_AVAILABLE else TextToSpeech.LANG_COUNTRY_AVAILABLE
        } else {
            TextToSpeech.LANG_AVAILABLE
        }
    }

    /**
     * Returns ISO3-ISO3 locale strings expected by Android `CHECK_TTS_DATA`
     * (`TextToSpeech.Engine.EXTRA_AVAILABLE_VOICES`).
     */
    fun availableCheckVoiceDataLocales(engineId: String): ArrayList<String> {
        val out = ArrayList<String>()
        val supported = supportedLanguagesForEngine(engineId)
        if ("ja" in supported) out.add("jpn-JPN")
        if ("en" in supported) {
            out.add("eng-USA")
            out.add("eng-GBR")
        }
        if ("zh" in supported) out.add("zho-CHN")
        if ("ko" in supported) out.add("kor-KOR")
        if ("fr" in supported) out.add("fra-FRA")
        if ("de" in supported) out.add("deu-DEU")
        if ("es" in supported) out.add("spa-ESP")
        if (out.isEmpty()) out.add("jpn-JPN")
        return out
    }

    fun encodeAndroidVoiceName(engineId: String, voiceId: String): String {
        val safeEngine = engineId.trim().ifEmpty { "default" }
        val safeVoice = voiceId.trim().ifEmpty { "default" }
        return "$VOICE_NAME_PREFIX$VOICE_NAME_SEP$safeEngine$VOICE_NAME_SEP$safeVoice"
    }

    fun decodeAndroidVoiceName(androidVoiceName: String?): Pair<String, String>? {
        val raw = androidVoiceName?.trim().orEmpty()
        if (!raw.startsWith("$VOICE_NAME_PREFIX$VOICE_NAME_SEP")) return null
        val rest = raw.removePrefix("$VOICE_NAME_PREFIX$VOICE_NAME_SEP")
        val sepIdx = rest.indexOf(VOICE_NAME_SEP)
        if (sepIdx <= 0) return null
        val engineId = rest.substring(0, sepIdx)
        val voiceId = rest.substring(sepIdx + VOICE_NAME_SEP.length)
        if (engineId.isBlank() || voiceId.isBlank()) return null
        return engineId to voiceId
    }

    /**
     * Resolves installed voice options for [engineId] from disk / catalog so `onGetVoices()`
     * can publish the active engine's available voices even before the neural runtime is loaded.
     */
    fun listVoiceOptionsForEngine(
        engineId: String,
        modelDir: File?,
        voiceDirs: List<File>,
        systemGuideVoices: List<EngineVoiceOption> = emptyList(),
    ): List<EngineVoiceOption> {
        return when (engineId) {
            IrodoriTtsOnnxEngine.ENGINE_ID,
            IrodoriCpuNativeEngine.ENGINE_ID,
            RemoteIrodoriServerEngine.ENGINE_ID,
            -> EngineVoiceCatalog.IRODORI_CAPTION_VOICES
            ChibiTtsEngine.ENGINE_ID -> EngineVoiceCatalog.CHIBI_VOICES
            SerifuTtsEngine.ENGINE_ID -> EngineVoiceCatalog.SERIFU_VOICES
            NeuTtsMiniEngine.ENGINE_ID -> EngineVoiceCatalog.buildNeuTtsVoices(modelDir)
            PokkaTtsEngine.ENGINE_ID -> EngineVoiceCatalog.buildPokkaVoices(modelDir) +
                EngineVoiceCatalog.scanReferenceWavVoices(voiceDirs)
            Lfm3AudioGgufEngine.ENGINE_ID -> EngineVoiceCatalog.buildLfm3Voices()
            PhononTtsEngine.ENGINE_ID -> EngineVoiceCatalog.buildPhononVoices(modelDir)
                .filter { it.isInstalled }
                .ifEmpty {
                    listOf(
                        EngineVoiceOption(
                            id = EngineVoiceCatalog.PHONON_DEFAULT_VOICE_ID,
                            displayName = "デフォルト (モデル標準)",
                            language = "ja",
                            locale = "ja-JP",
                            kind = com.wearai.localtts.server.voice.VoiceSourceKind.PHONON_LOCAL,
                            isInstalled = true,
                        ),
                    )
                }
            GoogleTtsSeedVcEngine.ENGINE_ID -> EngineVoiceCatalog.buildGoogleTtsVoices(systemGuideVoices)
            "qwen3-tts-mnn" -> {
                val builtins = EngineVoiceCatalog.parseQwen3SpeakersFromConfig(modelDir?.let { File(it, "config.json") })
                val refs = EngineVoiceCatalog.scanReferenceWavVoices(voiceDirs)
                (builtins + refs).ifEmpty { EngineVoiceCatalog.MOCK_VOICES.take(1) }
            }
            Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID -> EngineVoiceCatalog.LONGTAIL_VOICES
            "mock-pcm" -> EngineVoiceCatalog.MOCK_VOICES
            else -> listOf(
                EngineVoiceOption(
                    id = "default",
                    displayName = "デフォルト",
                    language = "ja",
                    locale = "ja-JP",
                    kind = com.wearai.localtts.server.voice.VoiceSourceKind.MOCK_PRESET,
                    isInstalled = true,
                ),
            )
        }
    }

    fun buildVoiceDescriptors(
        engineId: String,
        voiceOptions: List<EngineVoiceOption>,
    ): List<SystemVoiceDescriptor> {
        val isRemoteEngine = engineId == RemoteIrodoriServerEngine.ENGINE_ID
        val quality = when (engineId) {
            IrodoriTtsOnnxEngine.ENGINE_ID,
            IrodoriCpuNativeEngine.ENGINE_ID,
            RemoteIrodoriServerEngine.ENGINE_ID,
            -> Voice.QUALITY_VERY_HIGH
            PhononTtsEngine.ENGINE_ID,
            NeuTtsMiniEngine.ENGINE_ID,
            PokkaTtsEngine.ENGINE_ID,
            Lfm3AudioGgufEngine.ENGINE_ID,
            ChibiTtsEngine.ENGINE_ID,
            SerifuTtsEngine.ENGINE_ID,
            GoogleTtsSeedVcEngine.ENGINE_ID,
            "qwen3-tts-mnn",
            Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID,
            -> Voice.QUALITY_HIGH
            else -> Voice.QUALITY_NORMAL
        }
        val latency = when (engineId) {
            ChibiTtsEngine.ENGINE_ID,
            SerifuTtsEngine.ENGINE_ID,
            NeuTtsMiniEngine.ENGINE_ID,
            PokkaTtsEngine.ENGINE_ID,
            PhononTtsEngine.ENGINE_ID,
            "mock-pcm",
            -> Voice.LATENCY_LOW
            else -> Voice.LATENCY_NORMAL
        }

        val effectiveOptions = voiceOptions.filter { it.isInstalled }.ifEmpty {
            listOf(
                EngineVoiceOption(
                    id = EngineVoiceCatalog.defaultVoiceIdFor(engineId).ifBlank { "default" },
                    displayName = "Default",
                    language = "ja",
                    locale = "ja-JP",
                    kind = com.wearai.localtts.server.voice.VoiceSourceKind.MOCK_PRESET,
                    isInstalled = true,
                ),
            )
        }

        return effectiveOptions.map { option ->
            val locale = parseLocaleOrDefault(option.locale, option.language)
            SystemVoiceDescriptor(
                androidVoiceName = encodeAndroidVoiceName(engineId, option.id),
                engineId = engineId,
                voiceId = option.id,
                locale = locale,
                quality = quality,
                latency = latency,
                requiresNetwork = isRemoteEngine || !option.isOffline,
                features = emptySet(),
            )
        }
    }

    fun resolveDefaultVoiceName(
        engineId: String,
        selectedVoiceId: String,
        descriptors: List<SystemVoiceDescriptor>,
        requestedLang: String?,
    ): String {
        val targetIso2 = normalizeLanguageToIso2(requestedLang)
        val preferredEncoded = encodeAndroidVoiceName(
            engineId = engineId,
            voiceId = selectedVoiceId.ifBlank { EngineVoiceCatalog.defaultVoiceIdFor(engineId) },
        )
        val exactPreferred = descriptors.firstOrNull {
            it.androidVoiceName == preferredEncoded &&
                (requestedLang.isNullOrBlank() || it.locale.language.equals(targetIso2, ignoreCase = true))
        }
        if (exactPreferred != null) return exactPreferred.androidVoiceName

        val langMatched = descriptors.firstOrNull { it.locale.language.equals(targetIso2, ignoreCase = true) }
        if (langMatched != null) return langMatched.androidVoiceName

        return descriptors.firstOrNull()?.androidVoiceName ?: preferredEncoded
    }

    fun sampleTextForLanguage(lang: String?, country: String? = null): String {
        return when (normalizeLanguageToIso2(lang)) {
            "en" -> "This is a sample of speech synthesis from Local TTS."
            "zh" -> "这是本地语音合成引擎的语音测试。"
            "ko" -> "로컬 음성 합성 엔진의 음성 테스트입니다."
            else -> "これはローカルTTSの音声合成テストです。自然な音声で読み上げています。"
        }
    }

    private fun parseLocaleOrDefault(localeTag: String, language: String): Locale {
        if (localeTag.isNotBlank()) {
            val normalized = localeTag.replace('_', '-')
            val loc = Locale.forLanguageTag(normalized)
            if (loc.language.isNotBlank()) return loc
        }
        return if (language.equals("multilingual", ignoreCase = true)) {
            Locale.JAPAN
        } else {
            defaultLocaleForLanguage(language)
        }
    }
}
