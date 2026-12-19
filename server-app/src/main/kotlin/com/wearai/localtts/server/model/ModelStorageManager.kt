package com.wearai.localtts.server.model

import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.zip.ZipInputStream

enum class ModelReadiness(val label: String) {
    READY("配置済み"),
    INCOMPLETE("一部不足"),
    NOT_INSTALLED("未配置"),
}

data class ModelFileEntry(
    val relativePath: String,
    val sizeBytes: Long,
    val lastModifiedMs: Long,
)

data class ModelDownloadProgress(
    val engineId: String,
    val currentFile: String,
    val completedFiles: Int,
    val totalFiles: Int,
    val bytesDownloaded: Long,
    val totalBytes: Long,
    val isIndeterminate: Boolean = false,
) {
    val fraction: Float
        get() = when {
            totalBytes > 0L -> (bytesDownloaded.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f)
            totalFiles > 0 -> (completedFiles.toFloat() / totalFiles.toFloat()).coerceIn(0f, 1f)
            else -> 0f
        }
}

data class ModelCatalogSpec(
    val engineId: String,
    val displayName: String,
    val defaultSourceUrl: String,
    val sourceHint: String,
    val requiredExtensions: Set<String>,
)

data class ManagedModelInfo(
    val engineId: String,
    val displayName: String,
    val storageDirPath: String,
    val readiness: ModelReadiness,
    val readinessNote: String,
    val totalSizeBytes: Long,
    val files: List<ModelFileEntry>,
    val defaultSourceUrl: String,
    val sourceHint: String,
    val downloadProgress: ModelDownloadProgress? = null,
    val lastMessage: String = "",
)

data class ModelManagerUiState(
    val modelsRootPath: String = "",
    val totalStorageBytes: Long = 0L,
    val models: List<ManagedModelInfo> = emptyList(),
    val savedHfToken: String = "",
)

@Serializable
internal data class HfTreeNode(
    val type: String = "",
    val path: String = "",
    val size: Long = 0L,
    @SerialName("lfs") val lfs: HfLfsInfo? = null,
) {
    val effectiveSize: Long get() = lfs?.size ?: size
}

@Serializable
internal data class HfLfsInfo(
    val size: Long = 0L,
)

/**
 * Manages on-device TTS model directories (`models/<engineId>/`), inspects file sizes/dates,
 * deletes individual files or entire model folders, and downloads model packs directly from
 * Hugging Face repositories, `.zip` archives, or direct file URLs.
 */
class ModelStorageManager(
    private val modelsRootDir: File,
    private val okHttpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(20, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .build(),
    private val hfApiBaseUrl: String = "https://huggingface.co",
    private val loadPersistedHfToken: () -> String = { "" },
    private val persistHfToken: (String) -> Unit = {},
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val json = Json { ignoreUnknownKeys = true }

    private val activeDownloads = ConcurrentHashMap<String, Job>()
    private val progressByEngine = ConcurrentHashMap<String, ModelDownloadProgress>()
    private val messageByEngine = ConcurrentHashMap<String, String>()
    @Volatile
    private var savedHfToken: String = loadPersistedHfToken().trim()

    private val _state = MutableStateFlow(
        ModelManagerUiState(
            modelsRootPath = modelsRootDir.absolutePath,
            savedHfToken = savedHfToken,
        ),
    )
    val state: StateFlow<ModelManagerUiState> = _state.asStateFlow()

    init {
        refreshAll()
    }

    fun modelDirFor(engineId: String): File = File(modelsRootDir, engineId)

    fun updateHfToken(token: String) {
        val cleaned = token.trim()
        savedHfToken = cleaned
        persistHfToken(cleaned)
        _state.value = _state.value.copy(savedHfToken = cleaned)
    }

    fun refreshAll() {
        val infos = CATALOG.map { spec -> inspectModel(spec) }
        val totalBytes = infos.sumOf { it.totalSizeBytes }
        _state.value = ModelManagerUiState(
            modelsRootPath = modelsRootDir.absolutePath,
            totalStorageBytes = totalBytes,
            models = infos,
            savedHfToken = savedHfToken,
        )
    }

    fun startDownload(
        engineId: String,
        sourceInput: String,
        hfToken: String? = null,
    ): Job {
        cancelDownload(engineId)
        val trimmedSource = sourceInput.trim()
        val job = scope.launch {
            try {
                require(trimmedSource.isNotEmpty()) { "ダウンロード元URLまたはHugging Faceリポジトリを入力してください" }
                val targetDir = modelDirFor(engineId).apply { mkdirs() }
                messageByEngine[engineId] = "接続中..."
                updateProgress(
                    ModelDownloadProgress(
                        engineId = engineId,
                        currentFile = "ファイル一覧を取得中...",
                        completedFiles = 0,
                        totalFiles = 0,
                        bytesDownloaded = 0L,
                        totalBytes = 0L,
                        isIndeterminate = true,
                    ),
                )

                val effectiveToken = hfToken?.trim()?.ifEmpty { null } ?: savedHfToken.ifEmpty { null }
                val hfRepo = parseHuggingFaceRepo(trimmedSource)
                if (hfRepo != null) {
                    downloadFromHuggingFaceRepo(engineId, hfRepo, targetDir, effectiveToken)
                } else if (trimmedSource.lowercase().substringBefore("?").endsWith(".zip")) {
                    downloadAndExtractZip(engineId, trimmedSource, targetDir, effectiveToken)
                } else if (trimmedSource.startsWith("http://") || trimmedSource.startsWith("https://")) {
                    downloadSingleUrl(engineId, trimmedSource, targetDir, effectiveToken)
                } else {
                    error("未対応の形式です。Hugging Faceリポジトリ (例: gradium/phonon-40m-ja) または http(s) URL を指定してください。")
                }
                messageByEngine[engineId] = "ダウンロード完了"
            } catch (_: CancellationException) {
                messageByEngine[engineId] = "ダウンロードをキャンセルしました"
            } catch (t: Throwable) {
                messageByEngine[engineId] = "エラー: ${t.message ?: t::class.simpleName}"
            } finally {
                progressByEngine.remove(engineId)
                activeDownloads.remove(engineId)
                refreshAll()
            }
        }
        activeDownloads[engineId] = job
        return job
    }

    fun cancelDownload(engineId: String) {
        activeDownloads.remove(engineId)?.cancel()
        progressByEngine.remove(engineId)
        refreshAll()
    }

    fun deleteFile(engineId: String, relativePath: String): Boolean {
        val baseDir = modelDirFor(engineId).canonicalFile
        val target = File(baseDir, relativePath).canonicalFile
        if (!target.path.startsWith(baseDir.path + File.separator)) {
            return false
        }
        val deleted = target.delete()
        // Clean up empty parent directories inside model folder
        var parent = target.parentFile
        while (parent != null && parent != baseDir && parent.list()?.isEmpty() == true) {
            parent.delete()
            parent = parent.parentFile
        }
        if (deleted) {
            messageByEngine[engineId] = "削除しました: $relativePath"
        }
        refreshAll()
        return deleted
    }

    fun deleteAllModelFiles(engineId: String): Boolean {
        cancelDownload(engineId)
        val dir = modelDirFor(engineId)
        val ok = if (dir.exists()) dir.deleteRecursively() else true
        messageByEngine[engineId] = "モデルフォルダを削除しました"
        refreshAll()
        return ok
    }

    fun release() {
        activeDownloads.values.forEach { it.cancel() }
        activeDownloads.clear()
        scope.cancel()
    }

    private suspend fun downloadFromHuggingFaceRepo(
        engineId: String,
        repoId: String,
        targetDir: File,
        hfToken: String?,
    ) {
        val treeUrl = "${hfApiBaseUrl.trimEnd('/')}/api/models/$repoId/tree/main?recursive=true"
        val reqBuilder = Request.Builder().url(treeUrl)
        if (hfToken != null) {
            reqBuilder.header("Authorization", "Bearer $hfToken")
        }
        val nodes: List<HfTreeNode> = okHttpClient.newCall(reqBuilder.build()).execute().use { resp ->
            if (!resp.isSuccessful) {
                val hint = when (resp.code) {
                    401, 404 -> "（リポジトリが存在しないか非公開です。リポジトリIDまたはHFトークンを確認してください）"
                    403 -> "（アクセス拒否：Gatedモデルの場合はHFサイトで承諾し、HFトークンを設定してください）"
                    else -> ""
                }
                error("Hugging Face API エラー (HTTP ${resp.code}): $repoId$hint")
            }
            val bodyStr = resp.body?.string() ?: error("空のレスポンスです")
            json.decodeFromString(bodyStr)
        }

        val candidates = selectDownloadableFiles(engineId, nodes)
        if (candidates.isEmpty()) {
            error("リポジトリ '$repoId' にダウンロード対象のモデルファイルが見つかりませんでした")
        }

        val totalBytes = candidates.sumOf { it.effectiveSize.coerceAtLeast(0L) }
        var downloadedSoFar = 0L

        candidates.forEachIndexed { idx, node ->
            if (!kotlinx.coroutines.currentCoroutineContext().isActive) {
                throw CancellationException("Cancelled")
            }
            val fileUrl = "${hfApiBaseUrl.trimEnd('/')}/$repoId/resolve/main/${node.path}"
            val destFile = safeChildFile(targetDir, node.path)
            destFile.parentFile?.mkdirs()

            if (destFile.isFile && node.effectiveSize > 0L && destFile.length() == node.effectiveSize) {
                downloadedSoFar += destFile.length()
                updateProgress(
                    ModelDownloadProgress(
                        engineId = engineId,
                        currentFile = "${node.path} (取得済み)",
                        completedFiles = idx + 1,
                        totalFiles = candidates.size,
                        bytesDownloaded = downloadedSoFar,
                        totalBytes = totalBytes,
                        isIndeterminate = false,
                    ),
                )
                return@forEachIndexed
            }

            downloadUrlToFile(
                url = fileUrl,
                destFile = destFile,
                hfToken = hfToken,
                onChunk = { fileBytes, _ ->
                    updateProgress(
                        ModelDownloadProgress(
                            engineId = engineId,
                            currentFile = node.path,
                            completedFiles = idx,
                            totalFiles = candidates.size,
                            bytesDownloaded = downloadedSoFar + fileBytes,
                            totalBytes = totalBytes,
                            isIndeterminate = totalBytes <= 0L,
                        ),
                    )
                },
            )
            downloadedSoFar += destFile.length()
            updateProgress(
                ModelDownloadProgress(
                    engineId = engineId,
                    currentFile = node.path,
                    completedFiles = idx + 1,
                    totalFiles = candidates.size,
                    bytesDownloaded = downloadedSoFar,
                    totalBytes = totalBytes,
                    isIndeterminate = false,
                ),
            )
        }
    }

    private suspend fun downloadAndExtractZip(
        engineId: String,
        url: String,
        targetDir: File,
        hfToken: String?,
    ) {
        val tempZip = File(targetDir, ".download_archive.zip.part")
        try {
            downloadUrlToFile(
                url = url,
                destFile = tempZip,
                hfToken = hfToken,
                onChunk = { bytes, total ->
                    updateProgress(
                        ModelDownloadProgress(
                            engineId = engineId,
                            currentFile = "ZIPアーカイブをダウンロード中...",
                            completedFiles = 0,
                            totalFiles = 1,
                            bytesDownloaded = bytes,
                            totalBytes = total.coerceAtLeast(0L),
                            isIndeterminate = total <= 0L,
                        ),
                    )
                },
            )
            updateProgress(
                ModelDownloadProgress(
                    engineId = engineId,
                    currentFile = "ZIPを展開中...",
                    completedFiles = 0,
                    totalFiles = 1,
                    bytesDownloaded = tempZip.length(),
                    totalBytes = tempZip.length(),
                    isIndeterminate = true,
                ),
            )
            ZipInputStream(BufferedInputStream(tempZip.inputStream())).use { zis ->
                var entry = zis.nextEntry
                val buf = ByteArray(16 * 1024)
                while (entry != null) {
                    if (!kotlinx.coroutines.currentCoroutineContext().isActive) {
                        throw CancellationException("Cancelled")
                    }
                    if (!entry.isDirectory) {
                        val outFile = safeChildFile(targetDir, entry.name)
                        outFile.parentFile?.mkdirs()
                        FileOutputStream(outFile).use { fos ->
                            while (true) {
                                val n = zis.read(buf)
                                if (n <= 0) break
                                fos.write(buf, 0, n)
                            }
                        }
                    }
                    zis.closeEntry()
                    entry = zis.nextEntry
                }
            }
        } finally {
            tempZip.delete()
        }
    }

    private suspend fun downloadSingleUrl(
        engineId: String,
        url: String,
        targetDir: File,
        hfToken: String?,
    ) {
        val rawName = url.substringBefore("?").substringAfterLast('/').ifBlank { "model.bin" }
        val destFile = safeChildFile(targetDir, rawName)
        destFile.parentFile?.mkdirs()
        downloadUrlToFile(
            url = url,
            destFile = destFile,
            hfToken = hfToken,
            onChunk = { bytes, total ->
                updateProgress(
                    ModelDownloadProgress(
                        engineId = engineId,
                        currentFile = rawName,
                        completedFiles = 0,
                        totalFiles = 1,
                        bytesDownloaded = bytes,
                        totalBytes = total.coerceAtLeast(0L),
                        isIndeterminate = total <= 0L,
                    ),
                )
            },
        )
    }

    private suspend fun downloadUrlToFile(
        url: String,
        destFile: File,
        hfToken: String?,
        onChunk: (bytesWritten: Long, contentLength: Long) -> Unit,
    ) {
        val reqBuilder = Request.Builder().url(url)
        if (hfToken != null) {
            reqBuilder.header("Authorization", "Bearer $hfToken")
        }
        val partFile = File(destFile.parentFile, "${destFile.name}.part")
        try {
            okHttpClient.newCall(reqBuilder.build()).execute().use { resp ->
                if (!resp.isSuccessful) {
                    val hint = when (resp.code) {
                        401, 403 -> "（Gatedモデルまたは非公開リポジトリです。Hugging Faceサイトで利用規約に同意し、HFトークンを設定してください）"
                        else -> ""
                    }
                    error("ダウンロード失敗 (HTTP ${resp.code}): $url$hint")
                }
                val body = resp.body ?: error("レスポンスが空です: $url")
                val contentLength = body.contentLength()
                var written = 0L
                var lastReportMs = 0L
                val buf = ByteArray(32 * 1024)
                body.byteStream().use { input ->
                    FileOutputStream(partFile).use { output ->
                        while (true) {
                            if (!kotlinx.coroutines.currentCoroutineContext().isActive) {
                                throw CancellationException("Cancelled")
                            }
                            val n = input.read(buf)
                            if (n <= 0) break
                            output.write(buf, 0, n)
                            written += n
                            val now = System.currentTimeMillis()
                            if (now - lastReportMs >= 120L) {
                                lastReportMs = now
                                onChunk(written, contentLength)
                            }
                        }
                    }
                }
                onChunk(written, contentLength)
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
    }

    private fun inspectModel(spec: ModelCatalogSpec): ManagedModelInfo {
        val dir = modelDirFor(spec.engineId)
        val entries = if (dir.isDirectory) {
            dir.walkTopDown()
                .filter { it.isFile && !it.name.endsWith(".part") }
                .map { f ->
                    val rel = f.relativeTo(dir).invariantSeparatorsPath
                    ModelFileEntry(
                        relativePath = rel,
                        sizeBytes = f.length(),
                        lastModifiedMs = f.lastModified(),
                    )
                }
                .sortedBy { it.relativePath }
                .toList()
        } else {
            emptyList()
        }

        val totalSize = entries.sumOf { it.sizeBytes }
        val (readiness, note) = evaluateReadiness(spec, entries)
        return ManagedModelInfo(
            engineId = spec.engineId,
            displayName = spec.displayName,
            storageDirPath = dir.absolutePath,
            readiness = readiness,
            readinessNote = note,
            totalSizeBytes = totalSize,
            files = entries,
            defaultSourceUrl = spec.defaultSourceUrl,
            sourceHint = spec.sourceHint,
            downloadProgress = progressByEngine[spec.engineId],
            lastMessage = messageByEngine[spec.engineId].orEmpty(),
        )
    }

    private fun evaluateReadiness(
        spec: ModelCatalogSpec,
        files: List<ModelFileEntry>,
    ): Pair<ModelReadiness, String> {
        if (files.isEmpty()) {
            return ModelReadiness.NOT_INSTALLED to "ファイル未配置"
        }
        val names = files.map { it.relativePath.lowercase() }
        return when (spec.engineId) {
            IrodoriTtsOnnxEngine.ENGINE_ID -> {
                val onnxCount = names.count { it.endsWith(".onnx") }
                val hasText = names.any { it.contains("text_encoder") && it.endsWith(".onnx") }
                val hasDit = names.any { it.contains("dit_step") && it.endsWith(".onnx") }
                val hasDecoder = names.any {
                    (it.contains("decode") || it.contains("dacvae") || it.contains("vocos")) && it.endsWith(".onnx")
                }
                when {
                    hasText && hasDit && hasDecoder -> ModelReadiness.READY to "ONNX ${onnxCount}個 準備完了"
                    onnxCount > 0 -> ModelReadiness.INCOMPLETE to "ONNX ${onnxCount}個あり（text_encoder / dit_step / decoder を確認してください）"
                    else -> ModelReadiness.INCOMPLETE to "ONNX ファイルが見つかりません（要エクスポート済みONNXパック）"
                }
            }
            PhononTtsEngine.ENGINE_ID -> {
                val hasWeights = names.any { it.endsWith(".gguf") || it.endsWith(".safetensors") }
                if (hasWeights) {
                    ModelReadiness.READY to "モデル重み配置済み（実推論には liblocaltts_phonon_jni.so 同梱APKが必要）"
                } else {
                    ModelReadiness.INCOMPLETE to ".gguf / .safetensors が見つかりません"
                }
            }
            "qwen3-tts-mnn" -> {
                val mnnCount = names.count { it.endsWith(".mnn") }
                if (mnnCount > 0) {
                    ModelReadiness.READY to "MNN ${mnnCount}個配置済み（実推論には liblocaltts_qwen3_jni.so 同梱APKが必要）"
                } else {
                    ModelReadiness.INCOMPLETE to ".mnn モデルファイルが見つかりません"
                }
            }
            GoogleTtsSeedVcEngine.ENGINE_ID -> {
                val baseNames = names.map { it.substringAfterLast('/') }.toSet()
                val v2Required = setOf("content.onnx", "campplus.onnx", "regulator.onnx", "estimator.onnx", "vocoder.onnx")
                val hasV2Complete = v2Required.all { it in baseNames }
                val hasMelBasis = "mel_basis.npy" in baseNames
                val hasLegacyComplete = baseNames.any { it.startsWith("content_encoder") && it.endsWith(".onnx") } &&
                    baseNames.any { it.startsWith("seedvc_dit") && it.endsWith(".onnx") } &&
                    "vocoder.onnx" in baseNames
                when {
                    hasV2Complete -> {
                        val suffix = if (hasMelBasis) " + mel_basis.npy" else "（mel_basis.npy 省略時は内蔵Slaney基底を使用）"
                        ModelReadiness.READY to "Seed-VC v2 ONNX 5個$suffix 準備完了"
                    }
                    hasLegacyComplete -> ModelReadiness.READY to "Seed-VC カスタム ONNX 準備完了"
                    else -> ModelReadiness.INCOMPLETE to "Seed-VC ONNX 未完備（content/campplus/regulator/estimator/vocoder を確認。パススルー生Google音声はモデル不要で動作します）"
                }
            }
            else -> ModelReadiness.READY to "${files.size} ファイル配置済み"
        }
    }

    private fun updateProgress(progress: ModelDownloadProgress) {
        progressByEngine[progress.engineId] = progress
        refreshAll()
    }

    private fun safeChildFile(baseDir: File, relativePath: String): File {
        val clean = relativePath.trimStart('/', '\\')
        val base = baseDir.canonicalFile
        val resolved = File(base, clean).canonicalFile
        require(resolved.path.startsWith(base.path + File.separator) || resolved == base) {
            "不正なファイルパスです: $relativePath"
        }
        return resolved
    }

    companion object {
        val CATALOG: List<ModelCatalogSpec> = listOf(
            ModelCatalogSpec(
                engineId = IrodoriTtsOnnxEngine.ENGINE_ID,
                displayName = "Irodori-TTS (ONNX)",
                defaultSourceUrl = "Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8",
                sourceHint = "変換済み ONNX パックの HF リポジトリ ID（既定: Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8）または .zip URL を指定",
                requiredExtensions = setOf(".onnx", ".json"),
            ),
            ModelCatalogSpec(
                engineId = PhononTtsEngine.ENGINE_ID,
                displayName = "Phonon 40M (日本語)",
                defaultSourceUrl = "gradium/phonon-40m-ja",
                sourceHint = "公式 Hugging Face リポジトリ (gradium/phonon-40m-ja) から Q8 GGUF + tokenizer + config を直接ダウンロード可能",
                requiredExtensions = setOf(".gguf", ".safetensors", ".json"),
            ),
            ModelCatalogSpec(
                engineId = "qwen3-tts-mnn",
                displayName = "Qwen3-TTS (MNN)",
                defaultSourceUrl = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                sourceHint = "MNN 変換済みパックの HF リポジトリ ID または .zip URL を指定",
                requiredExtensions = setOf(".mnn", ".json"),
            ),
            ModelCatalogSpec(
                engineId = GoogleTtsSeedVcEngine.ENGINE_ID,
                displayName = "Google音声 + Seed-VC (ONNX)",
                defaultSourceUrl = "moonbox-dev/Seed-VC-v2-ONNX",
                sourceHint = "公開 ONNX パック（既定: moonbox-dev/Seed-VC-v2-ONNX の int8/ 一式 約718MB）または .zip URL を指定（未配置でもパススルー生Google音声は動作）",
                requiredExtensions = setOf(".onnx", ".npy", ".json"),
            ),
        )

        private val DOWNLOADABLE_EXTENSIONS = setOf(
            ".onnx", ".onnx_data", ".data", ".npy",
            ".gguf", ".mnn", ".safetensors",
            ".json", ".txt", ".model", ".vocab", ".bin", ".tiktoken",
        )

        /**
         * Parses `owner/repo` or `https://huggingface.co/owner/repo[/...]` into `owner/repo`.
         * Returns `null` for direct download URLs (`/resolve/`, `.zip`, or non-HF hosts).
         */
        fun parseHuggingFaceRepo(input: String): String? {
            val trimmed = input.trim().trimEnd('/')
            if (trimmed.isEmpty()) return null
            if (trimmed.contains("/resolve/") || trimmed.lowercase().endsWith(".zip")) return null

            val hfPrefix = Regex("^https?://(?:www\\.)?huggingface\\.co/([^/]+/[^/]+)(?:/tree/[^/]+)?$")
            val urlMatch = hfPrefix.matchEntire(trimmed)
            if (urlMatch != null) return urlMatch.groupValues[1]

            val bareRepo = Regex("^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
            if (bareRepo.matches(trimmed)) return trimmed
            return null
        }

        internal fun selectDownloadableFiles(engineId: String, nodes: List<HfTreeNode>): List<HfTreeNode> {
            val files = nodes.filter { it.type == "file" && it.path.isNotBlank() }
            val filtered = files.filter { node ->
                val lower = node.path.lowercase()
                val baseName = lower.substringAfterLast('/')
                if (
                    baseName.startsWith(".") ||
                    baseName == "readme.md" ||
                    baseName == "license" ||
                    baseName.endsWith(".md") ||
                    lower.startsWith("licenses/")
                ) {
                    return@filter false
                }
                DOWNLOADABLE_EXTENSIONS.any { lower.endsWith(it) }
            }
            // For Phonon, prefer q8.gguf over full fp32/safetensors if both exist so download stays ~75 MB
            if (engineId == PhononTtsEngine.ENGINE_ID) {
                val hasQ8Gguf = filtered.any { it.path.lowercase().endsWith(".gguf") }
                if (hasQ8Gguf) {
                    return filtered.filterNot { it.path.lowercase().endsWith(".safetensors") && !it.path.lowercase().contains("voice") }
                }
            }
            // For Irodori ONNX, skip redundant alternate decoders and non-ONNX voice_decoder blobs when primary dacvae_decode.onnx exists
            if (engineId == IrodoriTtsOnnxEngine.ENGINE_ID) {
                val hasPrimaryDacvae = filtered.any { it.path.lowercase().substringAfterLast('/') == "dacvae_decode.onnx" }
                val hasOnnx = filtered.any { it.path.lowercase().endsWith(".onnx") }
                return filtered.filterNot { node ->
                    val baseName = node.path.lowercase().substringAfterLast('/')
                    (hasPrimaryDacvae && (baseName == "dacvae_decode_int8.onnx" || baseName.startsWith("dacvae_decode_qnn"))) ||
                        (hasOnnx && baseName.startsWith("voice_decoder_") && baseName.endsWith(".bin"))
                }
            }
            // For Seed-VC ONNX (`moonbox-dev/Seed-VC-v2-ONNX`), prefer `int8/` subfolder over `fp16/` (~718 MB vs ~1.6 GB)
            if (engineId == GoogleTtsSeedVcEngine.ENGINE_ID) {
                val int8Files = filtered.filter { it.path.lowercase().startsWith("int8/") }
                if (int8Files.isNotEmpty()) {
                    return int8Files
                }
            }
            return filtered
        }

        fun formatByteSize(bytes: Long): String {
            if (bytes < 1024L) return "$bytes B"
            val kb = bytes / 1024.0
            if (kb < 1024.0) return "%.1f KB".format(kb)
            val mb = kb / 1024.0
            if (mb < 1024.0) return "%.1f MB".format(mb)
            val gb = mb / 1024.0
            return "%.2f GB".format(gb)
        }
    }
}
