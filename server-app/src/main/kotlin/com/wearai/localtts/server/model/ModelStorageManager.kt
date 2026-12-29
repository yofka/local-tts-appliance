package com.wearai.localtts.server.model

import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.PokkaModelVariant
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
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
    val hfTokenStatus: String = "",
    val isVerifyingToken: Boolean = false,
)

@Serializable
internal data class HfWhoAmIResponse(
    val name: String = "",
    val auth: HfAuthInfo? = null,
)

@Serializable
internal data class HfAuthInfo(
    val accessToken: HfAccessTokenInfo? = null,
)

@Serializable
internal data class HfAccessTokenInfo(
    val displayName: String = "",
    val role: String = "",
    val fineGrained: HfFineGrainedInfo? = null,
)

@Serializable
internal data class HfFineGrainedInfo(
    val canReadGatedRepos: Boolean? = null,
    val scoped: List<HfScopedEntry> = emptyList(),
)

@Serializable
internal data class HfScopedEntry(
    val entity: HfScopedEntity? = null,
    val permissions: List<String> = emptyList(),
)

@Serializable
internal data class HfScopedEntity(
    val name: String = "",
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
    private var savedHfToken: String = normalizeHfToken(loadPersistedHfToken())
    @Volatile
    private var hfTokenStatus: String = ""
    @Volatile
    private var isVerifyingToken: Boolean = false
    private var verifyTokenJob: Job? = null

    private val _state = MutableStateFlow(
        ModelManagerUiState(
            modelsRootPath = modelsRootDir.absolutePath,
            savedHfToken = savedHfToken,
            hfTokenStatus = hfTokenStatus,
            isVerifyingToken = isVerifyingToken,
        ),
    )
    val state: StateFlow<ModelManagerUiState> = _state.asStateFlow()

    init {
        refreshAll()
    }

    fun modelDirFor(engineId: String): File = File(modelsRootDir, engineId)

    fun updateHfToken(token: String) {
        val cleaned = normalizeHfToken(token)
        savedHfToken = cleaned
        hfTokenStatus = ""
        persistHfToken(cleaned)
        _state.value = _state.value.copy(
            savedHfToken = cleaned,
            hfTokenStatus = "",
        )
    }

    fun verifyHfToken(
        hfToken: String? = null,
        gatedRepoId: String = DEFAULT_GATED_CHECK_REPO,
    ): Job {
        verifyTokenJob?.cancel()
        val job = scope.launch {
            isVerifyingToken = true
            hfTokenStatus = "HFトークンと $gatedRepoId のアクセス権を確認中..."
            refreshAll()
            try {
                val effectiveToken = resolveEffectiveToken(hfToken)
                if (effectiveToken == null) {
                    hfTokenStatus = "エラー: HFトークンが未設定です。Hugging Face の Access Token (hf_...) を入力してください。"
                    return@launch
                }
                val invalidChar = findInvalidHeaderTokenChar(effectiveToken)
                if (invalidChar != null) {
                    hfTokenStatus = "エラー: HFトークンに不正な文字が含まれています（コピー時に余分な文字が混入していないか確認してください）。"
                    return@launch
                }

                val whoAmI = queryWhoAmI(effectiveToken)
                if (whoAmI == null) {
                    hfTokenStatus = "エラー: HFトークンが無効または期限切れです (HTTP 401)。Hugging Face でトークンを再確認してください。"
                    return@launch
                }

                val userLabel = whoAmI.name.ifBlank { "認証済みユーザー" }
                val tokenInfo = whoAmI.auth?.accessToken
                val fineGrained = tokenInfo?.fineGrained
                val isFineGrained = fineGrained != null
                val hasGatedScope = fineGrained == null ||
                    fineGrained.canReadGatedRepos == true ||
                    fineGrained.scoped.any { entry ->
                        entry.entity?.name.equals(gatedRepoId, ignoreCase = true) &&
                            entry.permissions.any { p -> p.contains("read", ignoreCase = true) }
                    }
                val roleLabel = when {
                    isFineGrained -> "Fine-grained (Gated読取: ${if (hasGatedScope) "ON" else "OFF"})"
                    tokenInfo?.role?.isNotBlank() == true -> tokenInfo.role
                    else -> "classic"
                }

                val probeUrl = "${hfApiBaseUrl.trimEnd('/')}/$gatedRepoId/resolve/main/config.json"
                val probeReq = Request.Builder()
                    .url(probeUrl)
                    .head()
                    .header("Authorization", "Bearer $effectiveToken")
                    .build()

                val probeResult = okHttpClient.newCall(probeReq).execute().use { resp ->
                    val errCode = resp.header("X-Error-Code").orEmpty()
                    val errMsg = resp.header("X-Error-Message").orEmpty()
                    Triple(resp.code, errCode, errMsg)
                }

                val (code, errCode, errMsg) = probeResult
                hfTokenStatus = when {
                    code in 200..299 ->
                        "OK: $userLabel [$roleLabel] — $gatedRepoId にアクセス可能です（ダウンロード可能）"
                    !hasGatedScope ->
                        "エラー: $userLabel の Fine-grained トークンで Gated リポジトリ読取権限が OFF です。" +
                            "Hugging Face のトークン設定で「Read access to contents of all public gated repos you can access」を有効にするか、Classic の Read トークンを使用してください。"
                    code == 403 || errCode.equals("GatedRepo", ignoreCase = true) ->
                        buildString {
                            append("エラー: トークンは有効 ($userLabel / $roleLabel) ですが、$gatedRepoId のアクセスが拒否されました (HTTP $code)。")
                            append("ブラウザで https://huggingface.co/$gatedRepoId にログインし、利用規約に同意（Agree and access repository）してください。")
                            if (errMsg.isNotBlank()) append(" [詳細: $errMsg]")
                        }
                    else ->
                        buildString {
                            append("エラー: トークンは有効 ($userLabel / $roleLabel) ですが、$gatedRepoId の確認に失敗しました (HTTP $code)。")
                            if (errMsg.isNotBlank()) append(" [詳細: $errMsg]")
                        }
                }
            } catch (_: CancellationException) {
                hfTokenStatus = "トークン確認をキャンセルしました"
            } catch (t: Throwable) {
                hfTokenStatus = "エラー: トークン確認に失敗しました (${t.message ?: t::class.simpleName})"
            } finally {
                isVerifyingToken = false
                refreshAll()
            }
        }
        verifyTokenJob = job
        return job
    }

    fun refreshAll() {
        val infos = CATALOG.map { spec -> inspectModel(spec) }
        val totalBytes = infos.sumOf { it.totalSizeBytes }
        _state.value = ModelManagerUiState(
            modelsRootPath = modelsRootDir.absolutePath,
            totalStorageBytes = totalBytes,
            models = infos,
            savedHfToken = savedHfToken,
            hfTokenStatus = hfTokenStatus,
            isVerifyingToken = isVerifyingToken,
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

                val effectiveToken = resolveEffectiveToken(hfToken)
                if (effectiveToken != null && findInvalidHeaderTokenChar(effectiveToken) != null) {
                    error("HFトークンに不正な文字が含まれています。余分な空白・改行・記号を除いて hf_... のみを入力してください。")
                }
                val (sourceBase, subdirFilter) = splitRepoSubdirFilter(trimmedSource)
                val hfRepo = parseHuggingFaceRepo(sourceBase)
                if (engineId == ChibiTtsEngine.ENGINE_ID && isDefaultChibiBundleSource(trimmedSource)) {
                    downloadDefaultChibiBundle(engineId, targetDir, effectiveToken)
                } else if (hfRepo != null) {
                    downloadFromHuggingFaceRepo(engineId, hfRepo, targetDir, effectiveToken, subdirFilter)
                } else if (trimmedSource.lowercase().substringBefore("?").endsWith(".zip")) {
                    downloadAndExtractZip(engineId, normalizeHuggingFaceUrl(trimmedSource), targetDir, effectiveToken)
                } else if (trimmedSource.startsWith("http://") || trimmedSource.startsWith("https://")) {
                    downloadSingleUrl(engineId, normalizeHuggingFaceUrl(trimmedSource), targetDir, effectiveToken)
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
        verifyTokenJob?.cancel()
        verifyTokenJob = null
        activeDownloads.values.forEach { it.cancel() }
        activeDownloads.clear()
        scope.cancel()
    }

    private fun resolveEffectiveToken(hfToken: String?): String? {
        val fromArg = normalizeHfToken(hfToken)
        if (fromArg.isNotEmpty()) return fromArg
        val fromSaved = normalizeHfToken(savedHfToken)
        return fromSaved.ifEmpty { null }
    }

    private fun queryWhoAmI(hfToken: String): HfWhoAmIResponse? {
        val whoAmIUrl = "${hfApiBaseUrl.trimEnd('/')}/api/whoami-v2"
        val req = Request.Builder()
            .url(whoAmIUrl)
            .header("Authorization", "Bearer $hfToken")
            .build()
        return runCatching {
            okHttpClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return@use null
                val bodyStr = resp.body?.string().orEmpty()
                if (bodyStr.isBlank()) return@use null
                json.decodeFromString<HfWhoAmIResponse>(bodyStr)
            }
        }.getOrNull()
    }

    private fun buildHfAuthFailureHint(
        httpCode: Int,
        repoId: String?,
        hfToken: String?,
        errorCode: String,
        errorMessage: String,
        responseBodySnippet: String,
    ): String {
        val detail = errorMessage.ifBlank { responseBodySnippet }.trim()
        val detailSuffix = if (detail.isNotBlank()) " [HF応答: $detail]" else ""
        if (httpCode != 401 && httpCode != 403) {
            return detailSuffix
        }
        if (hfToken.isNullOrBlank()) {
            val repoNote = repoId?.let { "https://huggingface.co/$it で利用規約に同意した上で、" } ?: ""
            return "（Gatedモデルまたは非公開リポジトリです。${repoNote}HFトークンを設定してください）$detailSuffix"
        }

        val whoAmI = queryWhoAmI(hfToken)
        if (whoAmI == null) {
            return "（設定されているHFトークンが無効または期限切れです。トークンを再確認・再発行してください）$detailSuffix"
        }

        val userLabel = whoAmI.name.ifBlank { "認証済みユーザー" }
        val fineGrained = whoAmI.auth?.accessToken?.fineGrained
        val lacksGatedPermission = fineGrained != null &&
            fineGrained.canReadGatedRepos != true &&
            (repoId == null || fineGrained.scoped.none { entry ->
                entry.entity?.name.equals(repoId, ignoreCase = true) &&
                    entry.permissions.any { p -> p.contains("read", ignoreCase = true) }
            })

        if (lacksGatedPermission) {
            return "（HFトークン[$userLabel]は有効ですが、Fine-grainedトークンの「Read access to contents of all public gated repos you can access」がOFFです。" +
                "Hugging Faceのトークン設定でこの権限をONにするか、ClassicのReadトークンを使用してください）$detailSuffix"
        }

        val isGated = errorCode.equals("GatedRepo", ignoreCase = true) ||
            detail.contains("gated", ignoreCase = true) ||
            detail.contains("authorized list", ignoreCase = true) ||
            detail.contains("restricted", ignoreCase = true)
        val repoUrl = repoId?.let { "https://huggingface.co/$it" } ?: "対象モデルページ"
        if (isGated || httpCode == 403) {
            return "（HFトークン[$userLabel]は有効ですがアクセス拒否されました。ブラウザで $repoUrl に同アカウントでログインし、" +
                "利用規約に同意（Agree and access repository）しているか確認してください）$detailSuffix"
        }
        return "（HFトークン[$userLabel]で認証に失敗しました。リポジトリ名とアクセス権限を確認してください）$detailSuffix"
    }

    private suspend fun downloadDefaultChibiBundle(
        engineId: String,
        targetDir: File,
        hfToken: String?,
    ) {
        val baseUrl = hfApiBaseUrl.trimEnd('/')
        val totalBytes = CHIBI_DEFAULT_BUNDLE.sumOf { it.expectedBytes }
        var downloadedSoFar = 0L

        CHIBI_DEFAULT_BUNDLE.forEachIndexed { idx, item ->
            if (!kotlinx.coroutines.currentCoroutineContext().isActive) {
                throw CancellationException("Cancelled")
            }
            val fileUrl = "$baseUrl/${item.repoId}/resolve/${item.revision}/${item.remotePath}"
            val destFile = safeChildFile(targetDir, item.localName)
            destFile.parentFile?.mkdirs()

            if (destFile.isFile && item.expectedBytes > 0L && destFile.length() == item.expectedBytes) {
                downloadedSoFar += destFile.length()
                updateProgress(
                    ModelDownloadProgress(
                        engineId = engineId,
                        currentFile = "${item.localName} (取得済み)",
                        completedFiles = idx + 1,
                        totalFiles = CHIBI_DEFAULT_BUNDLE.size,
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
                repoIdHint = item.repoId,
                onChunk = { fileBytes, _ ->
                    updateProgress(
                        ModelDownloadProgress(
                            engineId = engineId,
                            currentFile = item.localName,
                            completedFiles = idx,
                            totalFiles = CHIBI_DEFAULT_BUNDLE.size,
                            bytesDownloaded = downloadedSoFar + fileBytes,
                            totalBytes = totalBytes,
                            isIndeterminate = false,
                        ),
                    )
                },
            )
            downloadedSoFar += destFile.length()
            updateProgress(
                ModelDownloadProgress(
                    engineId = engineId,
                    currentFile = item.localName,
                    completedFiles = idx + 1,
                    totalFiles = CHIBI_DEFAULT_BUNDLE.size,
                    bytesDownloaded = downloadedSoFar,
                    totalBytes = totalBytes,
                    isIndeterminate = false,
                ),
            )
        }
    }

    private suspend fun downloadFromHuggingFaceRepo(
        engineId: String,
        repoId: String,
        targetDir: File,
        hfToken: String?,
        subdirFilter: String? = null,
    ) {
        val treeUrl = "${hfApiBaseUrl.trimEnd('/')}/api/models/$repoId/tree/main?recursive=true"
        val reqBuilder = Request.Builder().url(treeUrl)
        if (hfToken != null) {
            reqBuilder.header("Authorization", "Bearer $hfToken")
        }
        val nodes: List<HfTreeNode> = okHttpClient.newCall(reqBuilder.build()).execute().use { resp ->
            if (!resp.isSuccessful) {
                val errCode = resp.header("X-Error-Code").orEmpty()
                val errMsg = resp.header("X-Error-Message").orEmpty()
                val bodySnippet = runCatching { resp.body?.string().orEmpty().take(240) }.getOrDefault("")
                val hint = when (resp.code) {
                    401, 403 -> buildHfAuthFailureHint(
                        httpCode = resp.code,
                        repoId = repoId,
                        hfToken = hfToken,
                        errorCode = errCode,
                        errorMessage = errMsg,
                        responseBodySnippet = bodySnippet,
                    )
                    404 -> "（リポジトリが存在しないか非公開です。リポジトリIDまたはHFトークンを確認してください）"
                    else -> if (errMsg.isNotBlank()) " [$errMsg]" else ""
                }
                error("Hugging Face API エラー (HTTP ${resp.code}): $repoId$hint")
            }
            val bodyStr = resp.body?.string() ?: error("空のレスポンスです")
            json.decodeFromString(bodyStr)
        }

        val candidates = selectDownloadableFiles(engineId, nodes, subdirFilter)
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
                repoIdHint = repoId,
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
        repoIdHint: String? = null,
        onChunk: (bytesWritten: Long, contentLength: Long) -> Unit,
    ) {
        val normalizedUrl = normalizeHuggingFaceUrl(url)
        val reqBuilder = Request.Builder().url(normalizedUrl)
        val isHfTarget = isHuggingFaceHost(normalizedUrl, hfApiBaseUrl)
        if (hfToken != null && isHfTarget) {
            reqBuilder.header("Authorization", "Bearer $hfToken")
        }
        val partFile = File(destFile.parentFile, "${destFile.name}.part")
        try {
            okHttpClient.newCall(reqBuilder.build()).execute().use { resp ->
                if (!resp.isSuccessful) {
                    val errCode = resp.header("X-Error-Code").orEmpty()
                    val errMsg = resp.header("X-Error-Message").orEmpty()
                    val bodySnippet = runCatching { resp.body?.string().orEmpty().take(240) }.getOrDefault("")
                    val hint = if (isHfTarget && (resp.code == 401 || resp.code == 403)) {
                        val inferredRepo = repoIdHint ?: extractRepoIdFromResolveUrl(normalizedUrl)
                        buildHfAuthFailureHint(
                            httpCode = resp.code,
                            repoId = inferredRepo,
                            hfToken = hfToken,
                            errorCode = errCode,
                            errorMessage = errMsg,
                            responseBodySnippet = bodySnippet,
                        )
                    } else if (errMsg.isNotBlank()) {
                        " [$errMsg]"
                    } else {
                        ""
                    }
                    error("ダウンロード失敗 (HTTP ${resp.code}): $normalizedUrl$hint")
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
                val hasV4 = names.any { it.contains("text_encoder") && it.endsWith(".onnx") } &&
                    names.any { it.contains("dit_step") && it.endsWith(".onnx") }
                val hasV5 = names.any { it.contains("text_frontend") && it.endsWith(".onnx") } &&
                    names.any { (it.substringAfterLast('/').startsWith("dit.") || it.contains("dit_step")) && it.endsWith(".onnx") }
                val hasDecoder = names.any {
                    (it.contains("decode") || it.contains("dacvae") || it.contains("vocos")) && it.endsWith(".onnx")
                }
                when {
                    hasV5 && hasDecoder -> ModelReadiness.READY to "v5 8モデル構成 ONNX ${onnxCount}個 準備完了"
                    hasV4 && hasDecoder -> ModelReadiness.READY to "ONNX ${onnxCount}個 準備完了"
                    onnxCount > 0 -> ModelReadiness.INCOMPLETE to "ONNX ${onnxCount}個あり（text_encoder/text_frontend / dit / decoder を確認してください）"
                    else -> ModelReadiness.INCOMPLETE to "ONNX ファイルが見つかりません（要エクスポート済みONNXパック）"
                }
            }
            IrodoriCpuNativeEngine.ENGINE_ID -> {
                val ggufs = names.filter { it.endsWith(".gguf") }
                val hasMain = ggufs.any { !it.contains("fast-24k") && !it.endsWith(".voice.gguf") }
                val hasFast = ggufs.any { it.contains("fast") && (it.contains("24k") || it.contains("decoder")) }
                when {
                    hasMain && hasFast -> ModelReadiness.READY to "GGUF本体 + fast-24k.gguf 準備完了"
                    hasMain -> ModelReadiness.READY to "GGUF本体 準備完了（fast-24k.gguf 未配置時は内蔵48kHzデコーダ使用）"
                    else -> ModelReadiness.INCOMPLETE to ".gguf 本体モデルが見つかりません"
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
            NeuTtsMiniEngine.ENGINE_ID -> {
                val hasBackbone = names.any { it.endsWith(".gguf") && it.contains("backbone") }
                val hasDecoder = names.any { it.endsWith(".gguf") && it.contains("decoder") }
                val hasJaDict = names.any { it == "japanese/sys.dic" }
                val hasEncoder = names.any { it.endsWith(".gguf") && it.contains("encoder") }
                when {
                    hasBackbone && hasDecoder && hasJaDict -> {
                        val encNote = if (hasEncoder) " + VoiceEncoder(クローン対応)" else ""
                        ModelReadiness.READY to "Backbone + Decoder + OpenJTalk日本語辞書$encNote 準備完了"
                    }
                    hasBackbone && hasDecoder -> {
                        ModelReadiness.INCOMPLETE to "GGUF本体あり（日本語には japanese/sys.dic 等の辞書フォルダが必要）"
                    }
                    else -> {
                        ModelReadiness.INCOMPLETE to "neutts-backbone-q8_0.gguf / neutts-decoder-q8_0.gguf が見つかりません"
                    }
                }
            }
            PokkaTtsEngine.ENGINE_ID -> {
                val hasMiniQ8 = names.contains("pokka-mini-q8/model.safetensors") &&
                    names.contains("pokka-mini-q8/config.json") &&
                    names.contains("pokka-mini-q8/tokenizer-v5.json")
                val hasFlagshipQ8 = names.contains("pokka-q8/model.safetensors") &&
                    names.contains("pokka-q8/config.json") &&
                    names.contains("pokka-q8/tokenizer-v5.json")
                val hasMiniWeb = names.contains("pokka-mini-web/model.safetensors") &&
                    names.contains("pokka-mini-web/config.json") &&
                    names.contains("pokka-mini-web/tokenizer-v5.json")
                val hasFlat = names.contains("model.safetensors") &&
                    names.contains("config.json") &&
                    names.contains("tokenizer-v5.json")
                val readyVariants = buildList {
                    if (hasMiniQ8) add("Pokka Mini 1.1 Q8 (162MB・10s VADクローン可)")
                    if (hasFlagshipQ8) add("Pokka 1.1 Q8 (497MB・25言語)")
                    if (hasMiniWeb) add("Pokka Mini 1.1 Web (143MB)")
                    if (isEmpty() && hasFlat) add("Pokka バンドル")
                }
                if (readyVariants.isNotEmpty()) {
                    ModelReadiness.READY to "${readyVariants.joinToString(" + ")} 準備完了（日本語漢字読み向上には chibi-tts の Mecari / chibi-yomi 辞書を併用推奨）"
                } else {
                    ModelReadiness.INCOMPLETE to "pokka-mini-q8/model.safetensors + config.json + tokenizer-v5.json が見つかりません"
                }
            }
            Lfm3AudioGgufEngine.ENGINE_ID -> {
                val backbones = names.filter { Lfm3AudioGgufEngine.isBackboneFile(it.substringAfterLast('/')) }
                val mmprojs = names.filter { Lfm3AudioGgufEngine.isMmprojFile(it.substringAfterLast('/')) }
                when {
                    backbones.isNotEmpty() && mmprojs.isNotEmpty() -> {
                        ModelReadiness.READY to "Backbone (${backbones.size}個) + mmproj (${mmprojs.size}個) 準備完了"
                    }
                    backbones.isNotEmpty() -> {
                        ModelReadiness.INCOMPLETE to "Backbone GGUFあり（mmproj-LFM3-Audio-2B-*.gguf が不足しています）"
                    }
                    mmprojs.isNotEmpty() -> {
                        ModelReadiness.INCOMPLETE to "mmproj GGUFあり（LFM3-Audio-2B-*.gguf 本体が不足しています）"
                    }
                    else -> {
                        ModelReadiness.INCOMPLETE to "LFM3-Audio-2B-Q4_0.gguf + mmproj-LFM3-Audio-2B-Q4_0.gguf が見つかりません"
                    }
                }
            }
            ChibiTtsEngine.ENGINE_ID -> {
                val hasTts = names.any { it.endsWith(".gguf") && !it.contains("yomi") }
                val hasYomi = names.any { it.endsWith(".gguf") && it.contains("yomi") }
                val hasWords = names.any { it.substringAfterLast('/') == "words.tsv" }
                val hasMecari = names.any { it.endsWith(".bin.xz") }
                when {
                    hasTts && hasYomi && hasMecari -> {
                        val dictNote = if (hasWords) "+辞書" else ""
                        ModelReadiness.READY to "chibi-tts + chibi-yomi$dictNote + Google Mecari 準備完了"
                    }
                    hasTts && hasYomi -> {
                        val dictNote = if (hasWords) "+辞書" else ""
                        ModelReadiness.READY to "chibi-tts + chibi-yomi$dictNote 準備完了（Mecari 未配置）"
                    }
                    hasTts && hasMecari ->
                        ModelReadiness.READY to "chibi-tts + Google Mecari 準備完了（chibi-yomi 未配置）"
                    hasTts ->
                        ModelReadiness.INCOMPLETE to "chibi-tts 本体のみ配置済み（chibi-yomi または Mecari モデルが不足）"
                    else ->
                        ModelReadiness.INCOMPLETE to "chibi-tts-int4.gguf が見つかりません"
                }
            }
            SerifuTtsEngine.ENGINE_ID -> {
                val baseNames = names.map { it.substringAfterLast('/') }.toSet()
                val hasCore = setOf("text.onnx", "step.onnx", "decoder.onnx").all { it in baseNames }
                val hasConfig = "config.json" in baseNames
                val hasReadingDict = "reading.json" in baseNames
                when {
                    hasCore && hasConfig -> {
                        val dictNote = if (hasReadingDict) " + JMdict補助辞書" else ""
                        ModelReadiness.READY to "Serifu TTS ONNX 3本$dictNote 準備完了（文アクセント強化には chibi-tts の Mecari / chibi-yomi 併用推奨）"
                    }
                    hasCore -> ModelReadiness.READY to "Serifu TTS ONNX 3本 準備完了（config.json 未配置時は内蔵既定を使用）"
                    else -> ModelReadiness.INCOMPLETE to "models/text.onnx, step.onnx, decoder.onnx が不足しています"
                }
            }
            "qwen3-tts-mnn", "longtail-tts-mnn" -> {
                val hasInt4 = names.any { (it.startsWith("int4/") || it.startsWith("q4/") || it.startsWith("4bit/")) && it.endsWith(".mnn") }
                val hasInt8 = names.any { (it.startsWith("int8/") || it.startsWith("q8/") || it.startsWith("8bit/")) && it.endsWith(".mnn") }
                val mnnCount = names.count { it.endsWith(".mnn") }
                val hasSafetensors = names.any { it.endsWith(".safetensors") }
                when {
                    hasInt4 && hasInt8 -> ModelReadiness.READY to "MNN 4bit (int4/) + 8bit (int8/) 両方配置済み（計 ${mnnCount} .mnn）"
                    hasInt4 -> ModelReadiness.READY to "MNN 4bit (int4/) 配置済み（${mnnCount} .mnn）"
                    hasInt8 -> ModelReadiness.READY to "MNN 8bit (int8/) 配置済み（${mnnCount} .mnn）"
                    mnnCount > 0 -> ModelReadiness.READY to "MNN ${mnnCount}個配置済み"
                    hasSafetensors -> ModelReadiness.INCOMPLETE to "未変換の PyTorch safetensors のみ検出（MNN .mnn 形式への変換が必要）"
                    else -> ModelReadiness.INCOMPLETE to ".mnn モデルファイルが見つかりません"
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
        const val DEFAULT_GATED_CHECK_REPO = "gradium/phonon-40m-ja"
        const val NEUTTS_DEFAULT_REPO = "neuphonic/neutts-mini-1"

        val CATALOG: List<ModelCatalogSpec> = listOf(
            ModelCatalogSpec(
                engineId = IrodoriTtsOnnxEngine.ENGINE_ID,
                displayName = "Irodori-TTS (ONNX)",
                defaultSourceUrl = "Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8",
                sourceHint = "変換済み ONNX パックの HF リポジトリ ID（v4.1: Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8 / v5: withgumi/Irodori-TTS-v5-Small-MF-ONNX-int8）または .zip URL を指定",
                requiredExtensions = setOf(".onnx", ".json"),
            ),
            ModelCatalogSpec(
                engineId = IrodoriCpuNativeEngine.ENGINE_ID,
                displayName = "Irodori-TTS C++ GGUF (v5 PDD-2step)",
                defaultSourceUrl = "sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF",
                sourceHint = "nyosegawa/irodori-cpu ネイティブ C++ エンジン用 Q8_0 GGUF（既定: sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF 約1.76GB + 任意で fast-24k.gguf）",
                requiredExtensions = setOf(".gguf"),
            ),
            ModelCatalogSpec(
                engineId = PhononTtsEngine.ENGINE_ID,
                displayName = "Phonon 40M (日本語 / 4.5M EN)",
                defaultSourceUrl = "gradium/phonon-40m-ja",
                sourceHint = "Gatedモデル (CC BY-NC 4.0): 事前に huggingface.co/gradium/phonon-40m-ja で利用規約に同意し、Gated読取権限付きのHFトークンを設定してください（JA 40M Q8 約75MB / 超軽量英語9話者枠は gradium/phonon-4.5m-en-9voices 約11.5MB も指定可）",
                requiredExtensions = setOf(".gguf", ".safetensors", ".json"),
            ),
            ModelCatalogSpec(
                engineId = NeuTtsMiniEngine.ENGINE_ID,
                displayName = "NeuTTS Mini 1 v2.1 (KleidiAI・20話者・9言語)",
                defaultSourceUrl = NEUTTS_DEFAULT_REPO,
                sourceHint = "Gatedモデル (NeuTTS Open License 1.1・年商100万ドル未満商用可): 事前に huggingface.co/neuphonic/neutts-mini-1 で利用規約に同意しHFトークンを設定してください（本体75MB + 日本語辞書102MB + クローン用47MB）",
                requiredExtensions = setOf(".gguf", ".dic", ".bin", ".def"),
            ),
            ModelCatalogSpec(
                engineId = PokkaTtsEngine.ENGINE_ID,
                displayName = "Pokka 1.1 / Mini (v1.2・Apache-2.0・15/25言語)",
                defaultSourceUrl = PokkaTtsEngine.DEFAULT_REPO_ID,
                sourceHint = "Apache-2.0・HFトークン不要・商用OK: 既定 (bgub/pokka) で軽量版 pokka-mini-q8 (約162MB・15言語・10秒VADクローン・[word](/ipa/)対応) を取得。上位版は bgub/pokka#pokka-q8 (約497MB・25言語) を指定",
                requiredExtensions = setOf(".safetensors", ".json", ".gz"),
            ),
            ModelCatalogSpec(
                engineId = Lfm3AudioGgufEngine.ENGINE_ID,
                displayName = "LFM3-Audio-2B (llama.cpp・18言語)",
                defaultSourceUrl = Lfm3AudioGgufEngine.DEFAULT_REPO_ID,
                sourceHint = "HFトークン不要 (LFM Open License v1.0): 既定で最速・最小の Q4_0 + mmproj-Q4_0 (計約1.23GB) を自動取得。Q4_K_M / Q8_0 / mmproj-Q8_0 を追加配置すれば UI から量子化切替可",
                requiredExtensions = setOf(".gguf"),
            ),
            ModelCatalogSpec(
                engineId = ChibiTtsEngine.ENGINE_ID,
                displayName = "chibi-tts (chibi-yomi / Google Mecari)",
                defaultSourceUrl = CHIBI_DEFAULT_SOURCE,
                sourceHint = "Apache-2.0 / HFトークン不要: 既定 ($CHIBI_DEFAULT_SOURCE) で chibi-tts (3MB) + chibi-yomi (6.8MB + 英語辞書) + Google Mecari (25MB) の計約35MBを一括取得",
                requiredExtensions = setOf(".gguf", ".tsv", ".xz"),
            ),
            ModelCatalogSpec(
                engineId = SerifuTtsEngine.ENGINE_ID,
                displayName = "Serifu TTS (日本語・アクセント指定・6声)",
                defaultSourceUrl = SerifuTtsEngine.DEFAULT_REPO_ID,
                sourceHint = "CC BY-SA 4.0（decoder.onnxのみMIT・HFトークン不要・商用可/要クレジット）: 既定 (${SerifuTtsEngine.DEFAULT_REPO_ID}) から config.json + models/{text,step,decoder}.onnx + reading.json（計約134MB）を取得。クレジット: Serifu TTS by erlidev",
                requiredExtensions = setOf(".onnx", ".json"),
            ),
            ModelCatalogSpec(
                engineId = "qwen3-tts-mnn",
                displayName = "Qwen3-TTS (MNN)",
                defaultSourceUrl = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                sourceHint = "MNN 変換済みパックの HF リポジトリ ID または .zip URL を指定",
                requiredExtensions = setOf(".mnn", ".json"),
            ),
            ModelCatalogSpec(
                engineId = "longtail-tts-mnn",
                displayName = "LongTail-TTS 1.7B (MNN・日本語難読語特化・非商用)",
                defaultSourceUrl = "SakanaAI/longtail-tts",
                sourceHint = "export_qwen3_tts_mnn.ps1 (-RemoteSubDir longtail-tts-mnn) で MNN 変換して配置（longtail-tts-nc 非商用ライセンス）",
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
            ".json", ".txt", ".tsv", ".xz", ".gz", ".model", ".vocab", ".bin", ".tiktoken",
            ".dic", ".def", ".mtv",
        )

        const val CHIBI_DEFAULT_SOURCE = "simulacra-inc/chibi-tts"

        internal data class ChibiBundleAsset(
            val repoId: String,
            val revision: String,
            val remotePath: String,
            val localName: String,
            val expectedBytes: Long,
        )

        internal val CHIBI_DEFAULT_BUNDLE: List<ChibiBundleAsset> = listOf(
            ChibiBundleAsset(
                repoId = "simulacra-inc/chibi-tts",
                revision = "f1d97065f3bd87586e2af41aef24e9acc8569c95",
                remotePath = "chibi-runtime/chibi-tts-int4.gguf",
                localName = "chibi-tts-int4.gguf",
                expectedBytes = 3_100_096L,
            ),
            ChibiBundleAsset(
                repoId = "simulacra-inc/chibi-yomi",
                revision = "d76d99c3c193db5bdd3086cb1723e80fb70749fd",
                remotePath = "chibi-runtime/chibi-yomi-int4.gguf",
                localName = "chibi-yomi-int4.gguf",
                expectedBytes = 6_764_960L,
            ),
            ChibiBundleAsset(
                repoId = "simulacra-inc/chibi-yomi",
                revision = "d76d99c3c193db5bdd3086cb1723e80fb70749fd",
                remotePath = "words.tsv",
                localName = "words.tsv",
                expectedBytes = 193_974L,
            ),
            ChibiBundleAsset(
                repoId = "simulacra-inc/mecari-web",
                revision = "41b8a8faf84375525da1f8103066c6da9a260897",
                remotePath = "models/mecari_prons_pitch.bin.xz",
                localName = "mecari_prons_pitch.bin.xz",
                expectedBytes = 25_312_888L,
            ),
        )

        internal fun isDefaultChibiBundleSource(input: String): Boolean {
            val normalized = input.trim().trimEnd('/').lowercase()
            return normalized == CHIBI_DEFAULT_SOURCE ||
                normalized == "chibi-tts-pack" ||
                normalized == "https://huggingface.co/$CHIBI_DEFAULT_SOURCE" ||
                normalized == "https://hf.co/$CHIBI_DEFAULT_SOURCE"
        }

        /**
         * Normalizes a pasted Hugging Face token by removing surrounding quotes, full-width spaces,
         * control/zero-width characters, and accidental `Bearer ` prefixes.
         */
        fun normalizeHfToken(raw: String?): String {
            if (raw.isNullOrEmpty()) return ""
            var s = raw
                .replace("\u3000", " ")
                .replace("\u200B", "")
                .replace("\u200C", "")
                .replace("\u200D", "")
                .replace("\uFEFF", "")
                .replace("\r", "")
                .replace("\n", "")
                .trim()
            while (
                s.length >= 2 &&
                ((s.startsWith('"') && s.endsWith('"')) ||
                    (s.startsWith('\'') && s.endsWith('\'')) ||
                    (s.startsWith('`') && s.endsWith('`')))
            ) {
                s = s.substring(1, s.length - 1).trim()
            }
            while (s.regionMatches(0, "bearer ", 0, 7, ignoreCase = true)) {
                s = s.substring(7).trim()
            }
            return s
        }

        internal fun findInvalidHeaderTokenChar(token: String): Char? =
            token.firstOrNull { ch -> ch.code !in 0x21..0x7E }

        internal fun normalizeHuggingFaceUrl(url: String): String {
            val trimmed = url.trim()
            val hfAlias = Regex("^https?://(?:www\\.)?(?:huggingface\\.co|hf\\.co)(/.*)$", RegexOption.IGNORE_CASE)
            val match = hfAlias.matchEntire(trimmed)
            return if (match != null) "https://huggingface.co${match.groupValues[1]}" else trimmed
        }

        internal fun isHuggingFaceHost(url: String, hfApiBaseUrl: String): Boolean {
            val host = Regex("^https?://([^/:?]+)", RegexOption.IGNORE_CASE)
                .find(url)?.groupValues?.getOrNull(1)?.lowercase() ?: return false
            val baseHost = Regex("^https?://([^/:?]+)", RegexOption.IGNORE_CASE)
                .find(hfApiBaseUrl)?.groupValues?.getOrNull(1)?.lowercase()
            return host == "huggingface.co" ||
                host.endsWith(".huggingface.co") ||
                host == "hf.co" ||
                (baseHost != null && host == baseHost)
        }

        internal fun extractRepoIdFromResolveUrl(url: String): String? {
            val match = Regex("^https?://[^/]+/([^/]+/[^/]+)/resolve/").find(url)
            return match?.groupValues?.getOrNull(1)
        }

        /**
         * Parses `owner/repo` or `https://huggingface.co/owner/repo[/...]` into `owner/repo`.
         * Returns `null` for direct download URLs (`/resolve/`, `.zip`, or non-HF hosts).
         */
        fun parseHuggingFaceRepo(input: String): String? {
            val trimmed = input.trim().trimEnd('/')
            if (trimmed.isEmpty()) return null
            if (trimmed.contains("/resolve/") || trimmed.lowercase().endsWith(".zip")) return null

            val hfPrefix = Regex("^https?://(?:www\\.)?(?:huggingface\\.co|hf\\.co)/([^/]+/[^/]+)(?:/tree/[^/]+)?$")
            val urlMatch = hfPrefix.matchEntire(trimmed)
            if (urlMatch != null) return urlMatch.groupValues[1]

            val bareRepo = Regex("^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
            if (bareRepo.matches(trimmed)) return trimmed
            return null
        }

        internal fun splitRepoSubdirFilter(input: String): Pair<String, String?> {
            val trimmed = input.trim()
            val hashIdx = trimmed.indexOf('#')
            if (hashIdx <= 0) return trimmed to null
            val base = trimmed.substring(0, hashIdx).trim()
            val sub = trimmed.substring(hashIdx + 1).trim().trim('/').takeIf { it.isNotEmpty() }
            return base to sub
        }

        internal fun selectDownloadableFiles(
            engineId: String,
            nodes: List<HfTreeNode>,
            subdirFilter: String? = null,
        ): List<HfTreeNode> {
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
            if (!subdirFilter.isNullOrBlank()) {
                val prefix = "${subdirFilter.trim().trim('/').lowercase()}/"
                val subMatches = filtered.filter { it.path.lowercase().startsWith(prefix) }
                if (subMatches.isNotEmpty()) return subMatches
            }
            // For Pokka 1.0 (`bgub/pokka`), default to `pokka-mini-q8/` (~162 MB, 15 langs + Mimi cloning)
            // instead of downloading all 3 quantized variants + FP32 PyTorch checkpoints (>3 GB).
            if (engineId == PokkaTtsEngine.ENGINE_ID) {
                val defaultPrefix = "${PokkaModelVariant.MINI_Q8.hfSubdir}/"
                val miniFiles = filtered.filter { it.path.lowercase().startsWith(defaultPrefix) }
                if (miniFiles.isNotEmpty()) {
                    return miniFiles
                }
            }
            // For LFM3-Audio-2B GGUF, default to fastest/smallest Q4_0 + mmproj-Q4_0 (~1.23 GB) instead of pulling all quantizations (>10 GB)
            if (engineId == Lfm3AudioGgufEngine.ENGINE_ID) {
                val q40Pair = filtered.filter { node ->
                    val baseName = node.path.substringAfterLast('/').lowercase()
                    baseName == Lfm3AudioGgufEngine.DEFAULT_BACKBONE_FILE.lowercase() ||
                        baseName == Lfm3AudioGgufEngine.DEFAULT_MMPROJ_FILE.lowercase()
                }
                if (q40Pair.size == 2) {
                    return q40Pair
                }
                val firstBackbone = filtered
                    .filter { Lfm3AudioGgufEngine.isBackboneFile(it.path.substringAfterLast('/')) }
                    .minByOrNull { it.effectiveSize.takeIf { s -> s > 0 } ?: Long.MAX_VALUE }
                val firstMmproj = filtered
                    .filter { Lfm3AudioGgufEngine.isMmprojFile(it.path.substringAfterLast('/')) }
                    .minByOrNull { it.effectiveSize.takeIf { s -> s > 0 } ?: Long.MAX_VALUE }
                val pair = listOfNotNull(firstBackbone, firstMmproj)
                if (pair.isNotEmpty()) return pair
            }
            // For NeuTTS Mini 1, exclude Apple Neural Engine (.mlmodelc/) files on Android and keep GGUF + japanese/ dict + config.json
            if (engineId == NeuTtsMiniEngine.ENGINE_ID) {
                return filtered.filterNot { node ->
                    val lower = node.path.lowercase()
                    lower.contains(".mlmodelc/") || lower.endsWith(".mlmodelc")
                }
            }
            // For Phonon, prefer q8.gguf over full fp32/safetensors and alternate q4k.gguf so download stays ~75 MB
            if (engineId == PhononTtsEngine.ENGINE_ID) {
                val hasGguf = filtered.any { it.path.lowercase().endsWith(".gguf") }
                val hasQ8Gguf = filtered.any { it.path.lowercase().endsWith(".q8.gguf") }
                if (hasGguf) {
                    return filtered.filterNot { node ->
                        val lower = node.path.lowercase()
                        (lower.endsWith(".safetensors") && !lower.contains("voice")) ||
                            (hasQ8Gguf && lower.endsWith(".gguf") && !lower.endsWith(".q8.gguf"))
                    }
                }
            }
            // For Irodori ONNX, skip redundant/noisy alternate decoders (dacvae_decode_int8, dacvae_decoder.int8_dyn) when FP32/fast decoder exists
            if (engineId == IrodoriTtsOnnxEngine.ENGINE_ID) {
                val hasPrimaryDacvae = filtered.any {
                    val b = it.path.lowercase().substringAfterLast('/')
                    b == "dacvae_decode.onnx" || b == "dacvae_decoder.fp32_dyn.onnx" || b == "fast_decoder_24k.onnx"
                }
                val hasOnnx = filtered.any { it.path.lowercase().endsWith(".onnx") }
                return filtered.filterNot { node ->
                    val baseName = node.path.lowercase().substringAfterLast('/')
                    (hasPrimaryDacvae && (
                        baseName == "dacvae_decode_int8.onnx" ||
                            baseName == "dacvae_decoder.int8_dyn.onnx" ||
                            baseName.startsWith("dacvae_decode_qnn")
                        )) ||
                        (hasOnnx && baseName.startsWith("voice_decoder_") && baseName.endsWith(".bin"))
                }
            }
            // For Serifu TTS (`erlidev/serifu-tts`), keep config.json + core 3 ONNX + reading.json (~134 MB)
            // and exclude examples/, reference/, and Haqumei-only reader/reading ONNX files (~18 MB saved).
            if (engineId == SerifuTtsEngine.ENGINE_ID) {
                val serifuSelected = filtered.filter { node ->
                    val lower = node.path.lowercase()
                    val base = lower.substringAfterLast('/')
                    !lower.startsWith("examples/") &&
                        !lower.startsWith("reference/") &&
                        base in setOf("config.json", "text.onnx", "step.onnx", "decoder.onnx", "reading.json")
                }
                if (serifuSelected.isNotEmpty()) {
                    return serifuSelected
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
