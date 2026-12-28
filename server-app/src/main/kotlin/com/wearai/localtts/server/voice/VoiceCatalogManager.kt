package com.wearai.localtts.server.voice

import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.Qwen3TtsMnnEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit

data class VoiceCatalogUiState(
    val voicesByEngine: Map<String, List<EngineVoiceOption>> = emptyMap(),
    val referenceWavVoices: List<EngineVoiceOption> = emptyList(),
    val selectedVoiceByEngine: Map<String, String> = emptyMap(),
    val irodoriCustomCaption: String = "",
    val seedVcReferenceVoiceId: String = EngineVoiceCatalog.SEED_VC_SELF_REF_ID,
    val isLoadingCatalog: Boolean = false,
    val downloadingVoiceId: String? = null,
    val phononCatalogCount: Int = EngineVoiceCatalog.PHONON_BUILTIN_JA_CATALOG.size,
    val statusNotice: String = "",
) {
    fun voicesFor(engineId: String): List<EngineVoiceOption> = voicesByEngine[engineId].orEmpty()

    fun selectedVoiceIdFor(engineId: String): String =
        selectedVoiceByEngine[engineId]?.takeIf { it.isNotBlank() }
            ?: EngineVoiceCatalog.defaultVoiceIdFor(engineId)

    fun selectedVoiceOptionFor(engineId: String): EngineVoiceOption? {
        val id = selectedVoiceIdFor(engineId)
        val list = voicesFor(engineId)
        return list.firstOrNull { it.id == id } ?: list.firstOrNull()
    }

    fun resolveSelection(engineId: String): ResolvedVoiceSelection {
        val selectedId = selectedVoiceIdFor(engineId)
        val option = selectedVoiceOptionFor(engineId)
        val stylePrompt = when (engineId) {
            IrodoriTtsOnnxEngine.ENGINE_ID -> EngineVoiceCatalog.resolveIrodoriCaption(selectedId, irodoriCustomCaption)
            else -> option?.stylePrompt
        }
        val label = when {
            engineId == IrodoriTtsOnnxEngine.ENGINE_ID && selectedId == EngineVoiceCatalog.IRODORI_CUSTOM_VOICE_ID ->
                irodoriCustomCaption.trim().take(16).ifEmpty { "カスタム" }
            option != null -> option.displayName
            selectedId.isNotBlank() -> selectedId
            else -> "default"
        }
        return ResolvedVoiceSelection(
            engineId = engineId,
            voiceId = selectedId.ifBlank { "default" },
            displayLabel = label,
            styleInstruct = stylePrompt,
            vcReferenceVoiceId = if (engineId == GoogleTtsSeedVcEngine.ENGINE_ID) seedVcReferenceVoiceId else "",
        )
    }
}

/**
 * Coordinates live voice discovery across all TTS engines:
 *  - Android OS / Google TTS voices (supplied via [updateSystemTtsVoices])
 *  - Phonon local `.safetensors` + official `gradium/phonon-voices` catalog (165 voices, 256 KB each)
 *  - Irodori-TTS voice design caption presets + custom caption + reference WAVs
 *  - Qwen3-TTS `config.json` `spk_id` built-in speakers + reference WAVs
 *  - Mock PCM built-in test voices
 */
class VoiceCatalogManager(
    private val modelsRootDirs: List<File>,
    private val voiceDirs: List<File>,
    private val primaryVoicesDir: File = voiceDirs.first(),
    private val okHttpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .build(),
    private val hfBaseUrl: String = "https://huggingface.co",
    private val loadPersistedSelections: () -> Map<String, String> = { emptyMap() },
    private val persistSelections: (Map<String, String>) -> Unit = {},
    private val loadPersistedIrodoriCaption: () -> String = { "" },
    private val persistIrodoriCaption: (String) -> Unit = {},
    private val loadPersistedSeedVcRef: () -> String = { "" },
    private val persistSeedVcRef: (String) -> Unit = {},
    private val hfTokenProvider: () -> String = { "" },
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    @Volatile
    private var systemTtsVoices: List<EngineVoiceOption> = emptyList()

    @Volatile
    private var phononCatalogEntries: List<PhononCatalogEntry> = emptyList()

    private val _state = MutableStateFlow(
        VoiceCatalogUiState(
            selectedVoiceByEngine = loadPersistedSelections(),
            irodoriCustomCaption = loadPersistedIrodoriCaption(),
            seedVcReferenceVoiceId = loadPersistedSeedVcRef(),
        ),
    )
    val state: StateFlow<VoiceCatalogUiState> = _state.asStateFlow()

    init {
        loadCachedPhononCatalog()
        refreshAll()
    }

    fun resolveModelDir(engineId: String): File {
        for (root in modelsRootDirs) {
            val dir = File(root, engineId)
            if (dir.isDirectory && (dir.list()?.isNotEmpty() == true)) {
                return dir
            }
        }
        return File(modelsRootDirs.first(), engineId)
    }

    fun updateSystemTtsVoices(voices: List<EngineVoiceOption>) {
        systemTtsVoices = voices
        refreshAll()
    }

    fun refreshAll(statusNotice: String? = null) {
        loadCachedPhononCatalog()
        val refWavs = EngineVoiceCatalog.scanReferenceWavVoices(voiceDirs)
        val phononDir = resolveModelDir(PhononTtsEngine.ENGINE_ID)
        val phononVoices = EngineVoiceCatalog.buildPhononVoices(
            modelDir = phononDir,
            extraCatalogEntries = phononCatalogEntries,
        )
        val neuTtsDir = resolveModelDir(NeuTtsMiniEngine.ENGINE_ID)
        val neuTtsVoices = EngineVoiceCatalog.buildNeuTtsVoices(neuTtsDir)
        val pokkaDir = resolveModelDir(PokkaTtsEngine.ENGINE_ID)
        val pokkaVoices = EngineVoiceCatalog.buildPokkaVoices(pokkaDir) + refWavs
        val googleVoices = EngineVoiceCatalog.buildGoogleTtsVoices(systemTtsVoices)
        val irodoriVoices = EngineVoiceCatalog.IRODORI_CAPTION_VOICES
        val qwenConfig = File(resolveModelDir("qwen3-tts-mnn"), "config.json")
        val qwenBuiltins = EngineVoiceCatalog.parseQwen3SpeakersFromConfig(qwenConfig)
        val qwenVoices = qwenBuiltins + refWavs

        val byEngine = linkedMapOf(
            "mock-pcm" to EngineVoiceCatalog.MOCK_VOICES,
            GoogleTtsSeedVcEngine.ENGINE_ID to googleVoices,
            IrodoriTtsOnnxEngine.ENGINE_ID to irodoriVoices,
            PhononTtsEngine.ENGINE_ID to phononVoices,
            NeuTtsMiniEngine.ENGINE_ID to neuTtsVoices,
            PokkaTtsEngine.ENGINE_ID to pokkaVoices,
            Lfm3AudioGgufEngine.ENGINE_ID to EngineVoiceCatalog.buildLfm3Voices(),
            ChibiTtsEngine.ENGINE_ID to EngineVoiceCatalog.CHIBI_VOICES,
            SerifuTtsEngine.ENGINE_ID to EngineVoiceCatalog.SERIFU_VOICES,
            "qwen3-tts-mnn" to qwenVoices,
            Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID to EngineVoiceCatalog.LONGTAIL_VOICES,
            "zonos3-mini-ggml" to refWavs,
            "cosyvoice3-mnn" to refWavs,
        )

        val current = _state.value
        val validRefId = if (current.seedVcReferenceVoiceId.isNotBlank() &&
            refWavs.none { it.id == current.seedVcReferenceVoiceId }
        ) {
            EngineVoiceCatalog.SEED_VC_SELF_REF_ID
        } else {
            current.seedVcReferenceVoiceId
        }

        _state.value = current.copy(
            voicesByEngine = byEngine,
            referenceWavVoices = refWavs,
            seedVcReferenceVoiceId = validRefId,
            phononCatalogCount = (phononVoices.size - 1).coerceAtLeast(EngineVoiceCatalog.PHONON_BUILTIN_JA_CATALOG.size),
            statusNotice = statusNotice ?: current.statusNotice,
        )
    }

    fun selectVoice(engineId: String, voiceId: String) {
        val updated = _state.value.selectedVoiceByEngine.toMutableMap()
        updated[engineId] = voiceId
        persistSelections(updated)
        _state.value = _state.value.copy(selectedVoiceByEngine = updated)
    }

    fun updateIrodoriCustomCaption(caption: String) {
        persistIrodoriCaption(caption)
        val updated = _state.value.selectedVoiceByEngine.toMutableMap()
        if (caption.isNotBlank()) {
            updated[IrodoriTtsOnnxEngine.ENGINE_ID] = EngineVoiceCatalog.IRODORI_CUSTOM_VOICE_ID
            persistSelections(updated)
        }
        _state.value = _state.value.copy(
            selectedVoiceByEngine = updated,
            irodoriCustomCaption = caption,
        )
    }

    fun selectSeedVcReferenceVoice(voiceId: String) {
        persistSeedVcRef(voiceId)
        _state.value = _state.value.copy(seedVcReferenceVoiceId = voiceId)
    }

    fun importReferenceWav(fileName: String, wavBytes: ByteArray): Result<EngineVoiceOption> = runCatching {
        require(wavBytes.size >= 44) { "有効な WAV ファイルではありません (サイズ不足)" }
        val cleanStem = fileName
            .substringAfterLast('/')
            .substringAfterLast('\\')
            .substringBeforeLast('.')
            .replace(Regex("[^A-Za-z0-9_\\-ぁ-んァ-ヶ一-龥]"), "_")
            .trim('_')
            .ifBlank { "voice_${System.currentTimeMillis()}" }
        primaryVoicesDir.mkdirs()
        val target = File(primaryVoicesDir, "$cleanStem.wav")
        target.writeBytes(wavBytes)
        refreshAll(statusNotice = "参照WAVを追加しました: ${target.name}")
        _state.value.referenceWavVoices.firstOrNull { it.id == cleanStem }
            ?: EngineVoiceOption(
                id = cleanStem,
                displayName = cleanStem,
                language = "multilingual",
                description = "参照WAV (${target.name})",
                kind = VoiceSourceKind.REFERENCE_WAV,
                isInstalled = true,
                filePath = target.absolutePath,
            )
    }

    fun fetchFullPhononCatalogAsync() {
        scope.launch {
            fetchFullPhononCatalog()
        }
    }

    suspend fun fetchFullPhononCatalog(): Result<Int> {
        _state.value = _state.value.copy(
            isLoadingCatalog = true,
            statusNotice = "gradium/phonon-voices の全ボイス一覧を取得中...",
        )
        return runCatching {
            val url = "${hfBaseUrl.trimEnd('/')}/${EngineVoiceCatalog.PHONON_VOICES_REPO}/resolve/main/voices.jsonl"
            val reqBuilder = Request.Builder().url(url)
            val token = hfTokenProvider().trim()
            if (token.isNotEmpty()) {
                reqBuilder.header("Authorization", "Bearer $token")
            }
            val text = okHttpClient.newCall(reqBuilder.build()).execute().use { resp ->
                if (!resp.isSuccessful) {
                    error("カタログ取得失敗 (HTTP ${resp.code})")
                }
                resp.body?.string() ?: error("空のレスポンスです")
            }
            val parsed = EngineVoiceCatalog.parsePhononVoicesJsonl(text)
            require(parsed.isNotEmpty()) { "ボイスカタログの解析結果が空です" }
            val phononDir = resolveModelDir(PhononTtsEngine.ENGINE_ID).apply { mkdirs() }
            File(phononDir, EngineVoiceCatalog.PHONON_CATALOG_CACHE_FILE).writeText(text)
            phononCatalogEntries = parsed
            _state.value = _state.value.copy(isLoadingCatalog = false)
            refreshAll(statusNotice = "Phonon 公式カタログ ${parsed.size} ボイスを取得しました")
            parsed.size
        }.onFailure { err ->
            _state.value = _state.value.copy(
                isLoadingCatalog = false,
                statusNotice = "エラー: Phonon カタログ取得に失敗しました (${err.message})",
            )
        }
    }

    fun downloadPhononVoiceAsync(
        voice: EngineVoiceOption,
        selectOnSuccess: Boolean = true,
        onCompleted: (EngineVoiceOption) -> Unit = {},
    ) {
        scope.launch {
            val res = downloadPhononVoice(voice)
            res.onSuccess { installed ->
                if (selectOnSuccess) {
                    selectVoice(PhononTtsEngine.ENGINE_ID, installed.id)
                }
                onCompleted(installed)
            }
        }
    }

    suspend fun downloadPhononVoice(voice: EngineVoiceOption): Result<EngineVoiceOption> {
        val remoteFile = voice.remoteFilename?.takeIf { it.isNotBlank() }
            ?: "voices/${voice.id}.safetensors"
        _state.value = _state.value.copy(
            downloadingVoiceId = voice.id,
            statusNotice = "Phonon ボイス「${voice.displayName}」を取得中...",
        )
        return runCatching {
            val phononDir = resolveModelDir(PhononTtsEngine.ENGINE_ID).apply { mkdirs() }
            val voicesSubDir = File(phononDir, "voices").apply { mkdirs() }
            val destFile = File(voicesSubDir, "${voice.id}.safetensors")
            val partFile = File(voicesSubDir, "${voice.id}.safetensors.part")
            val url = "${hfBaseUrl.trimEnd('/')}/${EngineVoiceCatalog.PHONON_VOICES_REPO}/resolve/main/$remoteFile"
            val reqBuilder = Request.Builder().url(url)
            val token = hfTokenProvider().trim()
            if (token.isNotEmpty()) {
                reqBuilder.header("Authorization", "Bearer $token")
            }
            try {
                okHttpClient.newCall(reqBuilder.build()).execute().use { resp ->
                    if (!resp.isSuccessful) {
                        error("HTTP ${resp.code}")
                    }
                    val body = resp.body ?: error("空のレスポンス")
                    body.byteStream().use { input ->
                        FileOutputStream(partFile).use { output ->
                            input.copyTo(output)
                        }
                    }
                }
                if (destFile.exists()) destFile.delete()
                if (!partFile.renameTo(destFile)) {
                    partFile.copyTo(destFile, overwrite = true)
                    partFile.delete()
                }
            } catch (t: Throwable) {
                partFile.delete()
                throw t
            }
            val updated = voice.copy(
                kind = VoiceSourceKind.PHONON_LOCAL,
                isInstalled = true,
                filePath = destFile.absolutePath,
            )
            _state.value = _state.value.copy(downloadingVoiceId = null)
            refreshAll(statusNotice = "Phonon ボイス「${voice.displayName}」を取得しました")
            updated
        }.onFailure { err ->
            _state.value = _state.value.copy(
                downloadingVoiceId = null,
                statusNotice = "エラー: ボイス「${voice.displayName}」の取得に失敗しました (${err.message})",
            )
        }
    }

    fun downloadAllJapanesePhononVoicesAsync(onDone: () -> Unit = {}) {
        scope.launch {
            _state.value = _state.value.copy(
                isLoadingCatalog = true,
                statusNotice = "Phonon 日本語ボイス 6種をダウンロード中...",
            )
            var okCount = 0
            var failMsg: String? = null
            for (entry in EngineVoiceCatalog.PHONON_BUILTIN_JA_CATALOG) {
                val opt = EngineVoiceOption(
                    id = entry.voiceId,
                    displayName = entry.name,
                    language = entry.language,
                    locale = entry.locale,
                    gender = entry.gender.orEmpty(),
                    description = entry.description,
                    kind = VoiceSourceKind.PHONON_CATALOG,
                    isInstalled = false,
                    remoteFilename = entry.filename,
                )
                val res = downloadPhononVoice(opt)
                if (res.isSuccess) {
                    okCount++
                } else {
                    failMsg = res.exceptionOrNull()?.message
                }
            }
            _state.value = _state.value.copy(isLoadingCatalog = false)
            refreshAll(
                statusNotice = if (failMsg == null) {
                    "Phonon 日本語ボイス ${okCount}種をすべて取得しました"
                } else {
                    "日本語ボイス ${okCount}/6種取得（一部エラー: $failMsg）"
                },
            )
            onDone()
        }
    }

    fun release() {
        scope.cancel()
    }

    private fun loadCachedPhononCatalog() {
        val phononDir = resolveModelDir(PhononTtsEngine.ENGINE_ID)
        val cacheFile = File(phononDir, EngineVoiceCatalog.PHONON_CATALOG_CACHE_FILE)
        if (cacheFile.isFile) {
            runCatching {
                val parsed = EngineVoiceCatalog.parsePhononVoicesJsonl(cacheFile.readText())
                if (parsed.isNotEmpty()) {
                    phononCatalogEntries = parsed
                }
            }
        }
    }
}
