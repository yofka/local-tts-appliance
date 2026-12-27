package com.wearai.localtts.server.voice

import com.wearai.localtts.protocol.VoiceInfo
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.Qwen3TtsMnnEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import java.io.File
import java.util.Locale

enum class VoiceSourceKind {
    SYSTEM_TTS,
    PHONON_LOCAL,
    PHONON_CATALOG,
    IRODORI_CAPTION,
    REFERENCE_WAV,
    QWEN3_SPEAKER,
    CHIBI_SPEAKER,
    SERIFU_VOICE,
    NEUTTS_VOICE,
    POKKA_VOICE,
    LFM3_VOICE,
    MOCK_PRESET,
}

data class EngineVoiceOption(
    val id: String,
    val displayName: String,
    val language: String = "ja",
    val locale: String = "",
    val gender: String = "",
    val description: String = "",
    val kind: VoiceSourceKind,
    val isInstalled: Boolean = true,
    val isOffline: Boolean = true,
    val stylePrompt: String? = null,
    val filePath: String? = null,
    val remoteFilename: String? = null,
) {
    fun toVoiceInfo(): VoiceInfo = VoiceInfo(
        id = id,
        displayName = displayName,
        language = language,
        ready = isInstalled,
    )
}

@Serializable
data class PhononCatalogEntry(
    val filename: String = "",
    val name: String = "",
    @SerialName("voice_id") val voiceId: String = "",
    val language: String = "en",
    val locale: String = "",
    val gender: String? = null,
    val age: String? = null,
    val description: String = "",
)

data class ResolvedVoiceSelection(
    val engineId: String,
    val voiceId: String,
    val displayLabel: String,
    val styleInstruct: String? = null,
    val vcReferenceVoiceId: String = "",
)

/**
 * Pure-Kotlin catalog definitions, file scanners, and parsers for every supported TTS engine's
 * built-in voices, downloadable official voice packs, voice design captions, and reference WAVs.
 */
object EngineVoiceCatalog {
    const val AUTO_VOICE_ID = "auto"
    const val PHONON_DEFAULT_VOICE_ID = "default"
    const val PHONON_VOICES_REPO = "gradium/phonon-voices"
    const val PHONON_VOICES_JSONL_URL = "https://huggingface.co/$PHONON_VOICES_REPO/resolve/main/voices.jsonl"
    const val PHONON_CATALOG_CACHE_FILE = "voices_catalog.jsonl"

    const val IRODORI_AUTO_VOICE_ID = "irodori_auto"
    const val IRODORI_CUSTOM_VOICE_ID = "irodori_custom"
    const val SEED_VC_SELF_REF_ID = ""
    const val CHIBI_DEFAULT_VOICE_ID = ChibiTtsEngine.DEFAULT_VOICE_ID

    private val json = Json { ignoreUnknownKeys = true }

    fun buildNeuTtsVoices(modelDir: File? = null): List<EngineVoiceOption> {
        val result = ArrayList<EngineVoiceOption>()
        val seenIds = HashSet<String>()
        NeuTtsMiniEngine.BUILTIN_VOICES.forEach { spec ->
            seenIds.add(spec.id)
            result.add(
                EngineVoiceOption(
                    id = spec.id,
                    displayName = spec.displayName,
                    language = spec.language,
                    locale = spec.locale,
                    gender = spec.gender,
                    description = spec.description,
                    kind = VoiceSourceKind.NEUTTS_VOICE,
                    isInstalled = true,
                    isOffline = true,
                ),
            )
        }
        if (modelDir != null && modelDir.isDirectory) {
            listOf(File(modelDir, "voices"), modelDir).forEach { dir ->
                if (!dir.isDirectory) return@forEach
                dir.listFiles { f -> f.isFile && f.extension.equals("mtv", ignoreCase = true) }
                    ?.sortedBy { it.name.lowercase(Locale.ROOT) }
                    ?.forEach { mtv ->
                        val stem = mtv.nameWithoutExtension.lowercase(Locale.ROOT)
                        if (seenIds.add(stem)) {
                            result.add(
                                EngineVoiceOption(
                                    id = stem,
                                    displayName = "$stem (カスタム .mtv)",
                                    language = "ja",
                                    locale = "ja-JP",
                                    description = "カスタムボイスクローン (${mtv.name})",
                                    kind = VoiceSourceKind.NEUTTS_VOICE,
                                    isInstalled = true,
                                    isOffline = true,
                                    filePath = mtv.absolutePath,
                                ),
                            )
                        }
                    }
            }
        }
        return result
    }

    fun buildLfm3Voices(): List<EngineVoiceOption> =
        Lfm3AudioGgufEngine.BUILTIN_VOICES.map { spec ->
            EngineVoiceOption(
                id = spec.id,
                displayName = spec.displayName,
                language = spec.language,
                locale = spec.locale,
                gender = spec.gender,
                description = spec.description,
                kind = VoiceSourceKind.LFM3_VOICE,
                isInstalled = true,
                isOffline = true,
            )
        }

    fun buildPokkaVoices(modelDir: File? = null): List<EngineVoiceOption> {
        val result = ArrayList<EngineVoiceOption>()
        val seenIds = HashSet<String>()
        PokkaTtsEngine.BUILTIN_VOICES.forEach { spec ->
            seenIds.add(spec.id.lowercase(Locale.ROOT))
            result.add(
                EngineVoiceOption(
                    id = spec.id,
                    displayName = spec.displayName,
                    language = spec.language,
                    locale = spec.locale,
                    gender = spec.gender,
                    description = spec.description,
                    kind = VoiceSourceKind.POKKA_VOICE,
                    isInstalled = true,
                    isOffline = true,
                ),
            )
        }
        if (modelDir != null && modelDir.isDirectory) {
            val scanDirs = buildList {
                add(File(modelDir, "voices"))
                add(File(modelDir, "voices/presets"))
                modelDir.listFiles { f -> f.isDirectory && f.name.startsWith("pokka") }?.forEach { sub ->
                    add(File(sub, "voices"))
                    add(File(sub, "voices/presets"))
                }
            }
            scanDirs.forEach { dir ->
                if (!dir.isDirectory) return@forEach
                dir.listFiles { f -> f.isFile && f.extension.equals("safetensors", ignoreCase = true) }
                    ?.sortedBy { it.name.lowercase(Locale.ROOT) }
                    ?.forEach { st ->
                        val stem = st.nameWithoutExtension
                        if (seenIds.add(stem.lowercase(Locale.ROOT))) {
                            val isCloned = stem.startsWith("cloned_", ignoreCase = true)
                            result.add(
                                EngineVoiceOption(
                                    id = stem,
                                    displayName = if (isCloned) "$stem (クローン話者)" else "$stem (Pokka プリセット)",
                                    language = "ja",
                                    locale = "ja-JP",
                                    description = "Pokka voice_latents (${st.name})",
                                    kind = VoiceSourceKind.POKKA_VOICE,
                                    isInstalled = true,
                                    isOffline = true,
                                    filePath = st.absolutePath,
                                ),
                            )
                        }
                    }
            }
        }
        return result
    }

    val CHIBI_VOICES: List<EngineVoiceOption> = listOf(
        EngineVoiceOption(
            id = "yamato",
            displayName = "Yamato (男性・標準)",
            language = "ja",
            locale = "ja-JP",
            gender = "male",
            description = "chibi-tts 標準の男性ボイス (24 kHz)",
            kind = VoiceSourceKind.CHIBI_SPEAKER,
            isInstalled = true,
            isOffline = true,
        ),
        EngineVoiceOption(
            id = "mio",
            displayName = "Mio (女性・標準)",
            language = "ja",
            locale = "ja-JP",
            gender = "female",
            description = "chibi-tts 標準の女性ボイス (24 kHz)",
            kind = VoiceSourceKind.CHIBI_SPEAKER,
            isInstalled = true,
            isOffline = true,
        ),
    )

    val SERIFU_VOICES: List<EngineVoiceOption> = listOf(
        EngineVoiceOption(
            id = "Shiori",
            displayName = "栞 Shiori (柔らかい女性・既定)",
            language = "ja",
            locale = "ja-JP",
            gender = "female",
            description = "soft woman / 既定ボイス (Serifu TTS 24 kHz)",
            kind = VoiceSourceKind.SERIFU_VOICE,
            isInstalled = true,
            isOffline = true,
        ),
        EngineVoiceOption(
            id = "Nagi",
            displayName = "凪 Nagi (若い男性)",
            language = "ja",
            locale = "ja-JP",
            gender = "male",
            description = "young man (Serifu TTS 24 kHz)",
            kind = VoiceSourceKind.SERIFU_VOICE,
            isInstalled = true,
            isOffline = true,
        ),
        EngineVoiceOption(
            id = "Koharu",
            displayName = "小春 Koharu (若い女性)",
            language = "ja",
            locale = "ja-JP",
            gender = "female",
            description = "young woman (Serifu TTS 24 kHz)",
            kind = VoiceSourceKind.SERIFU_VOICE,
            isInstalled = true,
            isOffline = true,
        ),
        EngineVoiceOption(
            id = "Rin",
            displayName = "凛 Rin (芯のある女性)",
            language = "ja",
            locale = "ja-JP",
            gender = "female",
            description = "strong woman (Serifu TTS 24 kHz)",
            kind = VoiceSourceKind.SERIFU_VOICE,
            isInstalled = true,
            isOffline = true,
        ),
        EngineVoiceOption(
            id = "Toya",
            displayName = "冬弥 Toya (クールな男性)",
            language = "ja",
            locale = "ja-JP",
            gender = "male",
            description = "cool man (Serifu TTS 24 kHz)",
            kind = VoiceSourceKind.SERIFU_VOICE,
            isInstalled = true,
            isOffline = true,
        ),
        EngineVoiceOption(
            id = "Gen",
            displayName = "玄 Gen (低音の男性)",
            language = "ja",
            locale = "ja-JP",
            gender = "male",
            description = "deep man (Serifu TTS 24 kHz)",
            kind = VoiceSourceKind.SERIFU_VOICE,
            isInstalled = true,
            isOffline = true,
        ),
    )

    fun buildChibiVoices(runtimeVoiceIds: List<String> = emptyList()): List<EngineVoiceOption> {
        if (runtimeVoiceIds.isEmpty()) return CHIBI_VOICES
        val known = CHIBI_VOICES.associateBy { it.id }
        return runtimeVoiceIds.distinct().map { id ->
            known[id] ?: EngineVoiceOption(
                id = id,
                displayName = "$id (カスタム)",
                language = "ja",
                locale = "ja-JP",
                description = "chibi-tts モデル内蔵ボイス",
                kind = VoiceSourceKind.CHIBI_SPEAKER,
                isInstalled = true,
                isOffline = true,
            )
        }
    }

    val MOCK_VOICES: List<EngineVoiceOption> = listOf(
        EngineVoiceOption(
            id = "mock_baritone",
            displayName = "Warm Baritone (145Hz・既定)",
            language = "multilingual",
            gender = "male",
            description = "テスト用標準バリトン（145Hz基音）",
            kind = VoiceSourceKind.MOCK_PRESET,
        ),
        EngineVoiceOption(
            id = "mock_alto",
            displayName = "Clear Alto (220Hz・女性中音)",
            language = "multilingual",
            gender = "female",
            description = "テスト用アルト（220Hz基音）",
            kind = VoiceSourceKind.MOCK_PRESET,
        ),
        EngineVoiceOption(
            id = "mock_soprano",
            displayName = "Bright Soprano (290Hz・高音)",
            language = "multilingual",
            gender = "female",
            description = "テスト用ソプラノ（290Hz基音）",
            kind = VoiceSourceKind.MOCK_PRESET,
        ),
        EngineVoiceOption(
            id = "mock_bass",
            displayName = "Deep Bass (105Hz・低音)",
            language = "multilingual",
            gender = "male",
            description = "テスト用ディープバス（105Hz基音）",
            kind = VoiceSourceKind.MOCK_PRESET,
        ),
    )

    val IRODORI_CAPTION_VOICES: List<EngineVoiceOption> = listOf(
        EngineVoiceOption(
            id = IRODORI_AUTO_VOICE_ID,
            displayName = "おまかせ（デフォルト）",
            language = "ja",
            description = "キャプション未指定・セッション内話者自動固定",
            kind = VoiceSourceKind.IRODORI_CAPTION,
            stylePrompt = null,
        ),
        EngineVoiceOption(
            id = "irodori_female_calm",
            displayName = "落ち着いた大人の女性",
            language = "ja",
            gender = "female",
            description = "丁寧でクリアなナレーション調の女性声",
            kind = VoiceSourceKind.IRODORI_CAPTION,
            stylePrompt = "落ち着いた雰囲気の大人の女性の声。聞き手に優しく語りかけるように、クリアで明瞭に話す。",
        ),
        EngineVoiceOption(
            id = "irodori_female_bright",
            displayName = "明るく元気な若い女性",
            language = "ja",
            gender = "female",
            description = "ハキハキと親しみやすい明るい女性声",
            kind = VoiceSourceKind.IRODORI_CAPTION,
            stylePrompt = "明るく元気な若い女性の声。ハキハキとした親しみやすいトーンで軽快に話す。",
        ),
        EngineVoiceOption(
            id = "irodori_female_gentle",
            displayName = "優しく穏やかな女性",
            language = "ja",
            gender = "female",
            description = "柔らかく落ち着いた丁寧なトーン",
            kind = VoiceSourceKind.IRODORI_CAPTION,
            stylePrompt = "優しく穏やかな女性の声。柔らかく落ち着いたトーンで、丁寧に語りかけるように話す。",
        ),
        EngineVoiceOption(
            id = "irodori_girl_cute",
            displayName = "可愛い少女・アニメ風",
            language = "ja",
            gender = "female",
            description = "高めで甘く明るいアニメ調の声",
            kind = VoiceSourceKind.IRODORI_CAPTION,
            stylePrompt = "可愛らしい若い少女の声。高めで甘く、明るく無邪気なアニメ風のトーンで話す。",
        ),
        EngineVoiceOption(
            id = "irodori_female_whisper",
            displayName = "至近距離・囁き声",
            language = "ja",
            gender = "female",
            description = "耳元で囁くような小さく優しいトーン",
            kind = VoiceSourceKind.IRODORI_CAPTION,
            stylePrompt = "ごく至近距離から耳元で囁いている女性の声。非常に小さく優しく穏やかなトーン。",
        ),
        EngineVoiceOption(
            id = "irodori_male_calm",
            displayName = "低めの落ち着いた男性",
            language = "ja",
            gender = "male",
            description = "ニュースキャスター風の明瞭な低音男性声",
            kind = VoiceSourceKind.IRODORI_CAPTION,
            stylePrompt = "低めの落ち着いた大人の男性の声。ニュースキャスターのように明瞭で聞き取りやすく読み上げる。",
        ),
        EngineVoiceOption(
            id = "irodori_male_bright",
            displayName = "明るく爽やかな若い男性",
            language = "ja",
            gender = "male",
            description = "ハキハキと爽やかで元気な男性声",
            kind = VoiceSourceKind.IRODORI_CAPTION,
            stylePrompt = "明るく爽やかな若い男性の声。ハキハキとした元気で親しみやすいトーンで話す。",
        ),
        EngineVoiceOption(
            id = "irodori_male_deep",
            displayName = "渋く重厚なベテラン男性",
            language = "ja",
            gender = "male",
            description = "深く渋みのあるナレーション調の低音",
            kind = VoiceSourceKind.IRODORI_CAPTION,
            stylePrompt = "深く渋みのあるベテラン男性の低い声。重厚で落ち着いたナレーション調でゆっくりと話す。",
        ),
        EngineVoiceOption(
            id = IRODORI_CUSTOM_VOICE_ID,
            displayName = "カスタム声質プロンプト",
            language = "ja",
            description = "自由記述のキャプションで声質・トーンを指定",
            kind = VoiceSourceKind.IRODORI_CAPTION,
            stylePrompt = "",
        ),
    )

    /**
     * Built-in metadata for the 6 official Japanese voices in `gradium/phonon-voices`,
     * all compatible with `gradium/phonon-40m-ja` (`ba7a5a45@300`, 256 KB each).
     */
    val PHONON_BUILTIN_JA_CATALOG: List<PhononCatalogEntry> = listOf(
        PhononCatalogEntry(
            filename = "voices/hbEXKABK1hUi4NQZ.safetensors",
            name = "Yui",
            voiceId = "hbEXKABK1hUi4NQZ",
            language = "ja",
            locale = "ja-jp",
            gender = "female",
            age = "Young Adult",
            description = "落ち着いた安心感のある低め女性声（クリア・丁寧）",
        ),
        PhononCatalogEntry(
            filename = "voices/NzvUwgIwDOX0yHRH.safetensors",
            name = "Rina",
            voiceId = "NzvUwgIwDOX0yHRH",
            language = "ja",
            locale = "ja-jp",
            gender = "female",
            age = "Young Adult",
            description = "明るく親しみやすい標準日本語の女性声",
        ),
        PhononCatalogEntry(
            filename = "voices/DKEh7gWf5QisCWB8.safetensors",
            name = "Haruka",
            voiceId = "DKEh7gWf5QisCWB8",
            language = "ja",
            locale = "ja-jp",
            gender = "female",
            age = "Young Adult",
            description = "元気で明るい、少し深みのある女性声",
        ),
        PhononCatalogEntry(
            filename = "voices/P9Jm4SxNHyfNo00n.safetensors",
            name = "Kenji",
            voiceId = "P9Jm4SxNHyfNo00n",
            language = "ja",
            locale = "ja-jp",
            gender = "male",
            age = "Middle-age",
            description = "柔らかく優しい、落ち着いた信頼感のある男性声",
        ),
        PhononCatalogEntry(
            filename = "voices/X4bPnlXBXoWuBrEY.safetensors",
            name = "Takumi",
            voiceId = "X4bPnlXBXoWuBrEY",
            language = "ja",
            locale = "ja-jp",
            gender = "male",
            age = "Middle-age",
            description = "少し高めで味わいのある、はっきりした男性声",
        ),
        PhononCatalogEntry(
            filename = "voices/oTELpIPLXz0V1T0X.safetensors",
            name = "Haruto",
            voiceId = "oTELpIPLXz0V1T0X",
            language = "ja",
            locale = "ja-jp",
            gender = "male",
            age = "Middle-age",
            description = "温かく低めで滑らかな、親しみやすい男性声",
        ),
    )

    private val builtinJaDescriptionById: Map<String, String> =
        PHONON_BUILTIN_JA_CATALOG.associate { it.voiceId to it.description }

    fun parsePhononVoicesJsonl(rawJsonl: String): List<PhononCatalogEntry> {
        val out = ArrayList<PhononCatalogEntry>()
        rawJsonl.lineSequence().forEach { line ->
            val trimmed = line.trim()
            if (trimmed.isEmpty()) return@forEach
            val parsed = runCatching { json.decodeFromString<PhononCatalogEntry>(trimmed) }.getOrNull()
                ?: return@forEach
            val id = parsed.voiceId.ifBlank {
                parsed.filename.substringAfterLast('/').removeSuffix(".safetensors")
            }
            if (id.isNotBlank() && parsed.filename.isNotBlank()) {
                val localizedDesc = builtinJaDescriptionById[id] ?: parsed.description
                out.add(
                    parsed.copy(
                        voiceId = id,
                        description = localizedDesc,
                    ),
                )
            }
        }
        return out
    }

    fun buildPhononVoices(
        modelDir: File?,
        extraCatalogEntries: List<PhononCatalogEntry> = emptyList(),
    ): List<EngineVoiceOption> {
        val localFilesById = LinkedHashMap<String, File>()
        if (modelDir != null && modelDir.isDirectory) {
            listOf("voices", "embeddings").forEach { sub ->
                val subDir = File(modelDir, sub)
                if (subDir.isDirectory) {
                    subDir.listFiles { f -> f.isFile && f.extension.equals("safetensors", ignoreCase = true) }
                        ?.sortedBy { it.name }
                        ?.forEach { file ->
                            val stem = file.nameWithoutExtension
                            localFilesById.putIfAbsent(stem, file)
                        }
                }
            }
        }

        val defaultFile = modelDir?.let { File(it, "default-voice.safetensors") }
        val result = ArrayList<EngineVoiceOption>()
        result.add(
            EngineVoiceOption(
                id = PHONON_DEFAULT_VOICE_ID,
                displayName = "デフォルト (モデル標準)",
                language = "ja",
                locale = "ja-jp",
                description = "default-voice.safetensors（モデル同梱）",
                kind = VoiceSourceKind.PHONON_LOCAL,
                isInstalled = defaultFile?.isFile == true,
                filePath = defaultFile?.takeIf { it.isFile }?.absolutePath,
            ),
        )

        // Merge built-in Japanese catalog + cached full gradium/phonon-voices catalog
        val catalogById = LinkedHashMap<String, PhononCatalogEntry>()
        PHONON_BUILTIN_JA_CATALOG.forEach { catalogById[it.voiceId] = it }
        extraCatalogEntries.forEach { entry ->
            val existing = catalogById[entry.voiceId]
            if (existing == null) {
                catalogById[entry.voiceId] = entry
            } else {
                catalogById[entry.voiceId] = entry.copy(
                    description = builtinJaDescriptionById[entry.voiceId] ?: entry.description,
                )
            }
        }

        val consumedLocalIds = HashSet<String>()
        catalogById.values.forEach { entry ->
            val localFile = localFilesById[entry.voiceId] ?: localFilesById[entry.name]
            if (localFile != null) {
                consumedLocalIds.add(localFile.nameWithoutExtension)
            }
            val genderTag = when (entry.gender?.lowercase(Locale.ROOT)) {
                "female" -> "女性"
                "male" -> "男性"
                else -> ""
            }
            val label = buildString {
                append(entry.name.ifBlank { entry.voiceId })
                if (genderTag.isNotEmpty()) append(" ($genderTag)")
            }
            result.add(
                EngineVoiceOption(
                    id = localFile?.nameWithoutExtension ?: entry.voiceId,
                    displayName = label,
                    language = entry.language.ifBlank { "en" }.lowercase(Locale.ROOT),
                    locale = entry.locale,
                    gender = entry.gender.orEmpty().lowercase(Locale.ROOT),
                    description = entry.description,
                    kind = if (localFile != null) VoiceSourceKind.PHONON_LOCAL else VoiceSourceKind.PHONON_CATALOG,
                    isInstalled = localFile != null,
                    filePath = localFile?.absolutePath,
                    remoteFilename = entry.filename,
                ),
            )
        }

        // Include any custom user-placed *.safetensors not in the official catalog
        localFilesById.forEach { (stem, file) ->
            if (stem !in consumedLocalIds && !stem.equals(PHONON_DEFAULT_VOICE_ID, ignoreCase = true)) {
                result.add(
                    EngineVoiceOption(
                        id = stem,
                        displayName = stem.replace('_', ' ').replaceFirstChar { it.uppercase() },
                        language = "ja",
                        description = "ローカル音声 (${file.name})",
                        kind = VoiceSourceKind.PHONON_LOCAL,
                        isInstalled = true,
                        filePath = file.absolutePath,
                    ),
                )
            }
        }

        return result.sortedWith(
            compareBy<EngineVoiceOption>(
                { it.id != PHONON_DEFAULT_VOICE_ID },
                { it.language != "ja" },
                { !it.isInstalled },
                { it.language },
                { it.displayName.lowercase(Locale.ROOT) },
            ),
        )
    }

    /**
     * Extracts built-in speaker IDs from Qwen3-TTS `config.json` (`talker_config.spk_id`),
     * e.g. `Qwen3-TTS-12Hz-*-CustomVoice` (`Ono_Anna`, `Vivian`, `Ryan`, etc.).
     */
    fun parseQwen3SpeakersFromConfig(configFile: File?): List<EngineVoiceOption> {
        if (configFile == null || !configFile.isFile) return emptyList()
        val root = runCatching { json.parseToJsonElement(configFile.readText()).jsonObject }.getOrNull()
            ?: return emptyList()
        val talker = root["talker_config"] as? JsonObject ?: return emptyList()
        val spkId = talker["spk_id"] as? JsonObject ?: return emptyList()
        return spkId.keys.sorted().map { name ->
            val inferredLang = when {
                name.contains("anna", ignoreCase = true) -> "ja"
                name.contains("sohee", ignoreCase = true) -> "ko"
                name.contains("ryan", ignoreCase = true) || name.contains("aiden", ignoreCase = true) -> "en"
                else -> "multilingual"
            }
            EngineVoiceOption(
                id = name,
                displayName = name.replace('_', ' '),
                language = inferredLang,
                description = "Qwen3-TTS 内蔵話者 (spk_id)",
                kind = VoiceSourceKind.QWEN3_SPEAKER,
                isInstalled = true,
            )
        }
    }

    fun scanReferenceWavVoices(voiceDirs: List<File>): List<EngineVoiceOption> {
        val seen = LinkedHashSet<String>()
        val out = ArrayList<EngineVoiceOption>()
        voiceDirs.forEach { dir ->
            if (!dir.isDirectory) return@forEach
            dir.listFiles { f -> f.isFile && f.extension.equals("wav", ignoreCase = true) }
                ?.sortedBy { it.name.lowercase(Locale.ROOT) }
                ?.forEach { wav ->
                    val id = wav.nameWithoutExtension
                    if (seen.add(id)) {
                        val kb = (wav.length() / 1024L).coerceAtLeast(1L)
                        out.add(
                            EngineVoiceOption(
                                id = id,
                                displayName = id.replace('_', ' ').replaceFirstChar { it.uppercase() },
                                language = "multilingual",
                                description = "参照WAV (${wav.name}, ${kb}KB)",
                                kind = VoiceSourceKind.REFERENCE_WAV,
                                isInstalled = true,
                                filePath = wav.absolutePath,
                            ),
                        )
                    }
                }
        }
        return out
    }

    fun formatAndroidVoiceDisplayName(
        voiceName: String,
        localeTag: String,
        isNetwork: Boolean,
    ): String {
        val lowerName = voiceName.lowercase(Locale.ROOT)
        val langPrefix = when {
            localeTag.startsWith("ja", ignoreCase = true) -> "日本語"
            localeTag.startsWith("en-US", ignoreCase = true) -> "英語(US)"
            localeTag.startsWith("en-GB", ignoreCase = true) -> "英語(UK)"
            localeTag.startsWith("en", ignoreCase = true) -> "英語"
            localeTag.startsWith("zh", ignoreCase = true) -> "中国語"
            localeTag.startsWith("ko", ignoreCase = true) -> "韓国語"
            localeTag.startsWith("fr", ignoreCase = true) -> "仏語"
            localeTag.startsWith("de", ignoreCase = true) -> "独語"
            localeTag.startsWith("es", ignoreCase = true) -> "西語"
            else -> localeTag.ifBlank { "OS" }
        }
        val shortCode = Regex("-x-([a-z0-9]+)-").find(lowerName)?.groupValues?.getOrNull(1)
            ?: voiceName.substringAfterLast('-').takeIf { it.isNotBlank() && it != "local" && it != "network" }
        val modeTag = if (isNetwork) "ネット" else "ローカル"
        return if (!shortCode.isNullOrBlank()) {
            "$langPrefix [$shortCode] ($modeTag)"
        } else {
            "$langPrefix $voiceName ($modeTag)"
        }
    }

    fun buildGoogleTtsVoices(systemVoices: List<EngineVoiceOption>): List<EngineVoiceOption> {
        val autoOption = EngineVoiceOption(
            id = AUTO_VOICE_ID,
            displayName = "自動（既定オフライン）",
            language = "ja",
            locale = "ja-JP",
            description = "OS 既定の高品質オフライン日本語ボイスを自動選択",
            kind = VoiceSourceKind.SYSTEM_TTS,
            isInstalled = true,
            isOffline = true,
        )
        val sorted = systemVoices
            .distinctBy { it.id }
            .sortedWith(
                compareBy<EngineVoiceOption>(
                    { !it.language.equals("ja", ignoreCase = true) },
                    { !it.isOffline },
                    { it.language.lowercase(Locale.ROOT) },
                    { it.displayName.lowercase(Locale.ROOT) },
                ),
            )
        return listOf(autoOption) + sorted
    }

    val LONGTAIL_VOICES: List<EngineVoiceOption> = listOf(
        EngineVoiceOption(
            id = Qwen3TtsMnnEngine.DEFAULT_CUSTOM_VOICE_SPEAKER,
            displayName = "LongTail 既定話者 (ref_audio・日本語)",
            language = "ja",
            locale = "ja-JP",
            description = "Sakana AI LongTail-TTS 組み込み話者 (JVS x-vector / リファレンス不要・非商用)",
            kind = VoiceSourceKind.QWEN3_SPEAKER,
            isInstalled = true,
            isOffline = true,
        ),
    )

    fun defaultVoiceIdFor(engineId: String): String = when (engineId) {
        GoogleTtsSeedVcEngine.ENGINE_ID -> AUTO_VOICE_ID
        PhononTtsEngine.ENGINE_ID -> PHONON_DEFAULT_VOICE_ID
        NeuTtsMiniEngine.ENGINE_ID -> NeuTtsMiniEngine.DEFAULT_VOICE_ID
        PokkaTtsEngine.ENGINE_ID -> PokkaTtsEngine.DEFAULT_VOICE_ID
        Lfm3AudioGgufEngine.ENGINE_ID -> Lfm3AudioGgufEngine.DEFAULT_VOICE_ID
        ChibiTtsEngine.ENGINE_ID -> CHIBI_DEFAULT_VOICE_ID
        SerifuTtsEngine.ENGINE_ID -> SerifuTtsEngine.DEFAULT_VOICE_ID
        Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID -> Qwen3TtsMnnEngine.DEFAULT_CUSTOM_VOICE_SPEAKER
        IrodoriTtsOnnxEngine.ENGINE_ID,
        IrodoriCpuNativeEngine.ENGINE_ID -> IRODORI_AUTO_VOICE_ID
        "mock-pcm" -> MOCK_VOICES.first().id
        else -> ""
    }

    fun resolveIrodoriCaption(voiceId: String, customCaption: String): String? {
        if (voiceId == IRODORI_CUSTOM_VOICE_ID) {
            return customCaption.trim().ifEmpty { null }
        }
        return IRODORI_CAPTION_VOICES.firstOrNull { it.id == voiceId }?.stylePrompt?.takeIf { it.isNotBlank() }
    }
}
