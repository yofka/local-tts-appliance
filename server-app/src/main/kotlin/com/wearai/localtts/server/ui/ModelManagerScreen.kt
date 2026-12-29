package com.wearai.localtts.server.ui

import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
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
import com.wearai.localtts.server.model.ManagedModelInfo
import com.wearai.localtts.server.model.ModelManagerUiState
import com.wearai.localtts.server.model.ModelReadiness
import com.wearai.localtts.server.model.ModelStorageManager
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

internal object ModelManagerToc {
    const val SECTION_STORAGE_AND_TOKEN = "storage_and_token"
    const val MODEL_SECTION_PREFIX = "model:"

    fun modelSectionId(engineId: String): String = "$MODEL_SECTION_PREFIX$engineId"
}

internal fun shortModelTocLabel(engineId: String, displayName: String): String = when (engineId) {
    IrodoriTtsOnnxEngine.ENGINE_ID -> "Irodori ONNX"
    IrodoriCpuNativeEngine.ENGINE_ID -> "Irodori C++"
    PhononTtsEngine.ENGINE_ID -> "Phonon 40M"
    NeuTtsMiniEngine.ENGINE_ID -> "NeuTTS Mini"
    PokkaTtsEngine.ENGINE_ID -> "Pokka"
    Lfm3AudioGgufEngine.ENGINE_ID -> "LFM3-Audio"
    ChibiTtsEngine.ENGINE_ID -> "chibi-tts"
    SerifuTtsEngine.ENGINE_ID -> "Serifu TTS"
    Qwen3TtsMnnEngine.ENGINE_ID -> "Qwen3-TTS"
    Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID -> "LongTail 1.7B"
    GoogleTtsSeedVcEngine.ENGINE_ID -> "Seed-VC"
    else -> {
        val base = displayName
            .substringBefore(" (")
            .substringBefore("（")
            .trim()
            .ifEmpty { engineId }
        if (base.length > 16) base.take(15) + "…" else base
    }
}

internal fun buildModelManagerTocEntries(
    state: ModelManagerUiState,
    hasTokenInput: Boolean = state.savedHfToken.isNotBlank(),
): List<TocEntry> {
    val entries = mutableListOf<TocEntry>()
    val tokenStatusLabel = when {
        state.isVerifyingToken -> "確認中"
        hasTokenInput -> "HF保存済"
        else -> null
    }
    val tokenStatusTone = when {
        state.isVerifyingToken -> TocBadgeTone.PRIMARY
        hasTokenInput -> TocBadgeTone.SECONDARY
        else -> TocBadgeTone.NEUTRAL
    }
    entries += TocEntry(
        id = ModelManagerToc.SECTION_STORAGE_AND_TOKEN,
        numberLabel = "1",
        title = "保存先パス・HFトークン設定",
        shortLabel = "保存先・HF",
        statusLabel = tokenStatusLabel,
        statusTone = tokenStatusTone,
    )
    state.models.forEachIndexed { index, info ->
        val prog = info.downloadProgress
        val (statusLabel, statusTone) = when {
            prog != null -> {
                val label = if (!prog.isIndeterminate && prog.totalBytes > 0L) {
                    "DL ${(prog.fraction * 100f).toInt()}%"
                } else {
                    "DL中"
                }
                label to TocBadgeTone.PRIMARY
            }
            info.readiness == ModelReadiness.READY -> info.readiness.label to TocBadgeTone.SECONDARY
            info.readiness == ModelReadiness.INCOMPLETE -> info.readiness.label to TocBadgeTone.TERTIARY
            else -> info.readiness.label to TocBadgeTone.NEUTRAL
        }
        entries += TocEntry(
            id = ModelManagerToc.modelSectionId(info.engineId),
            numberLabel = (index + 2).toString(),
            title = info.displayName,
            shortLabel = shortModelTocLabel(info.engineId, info.displayName),
            statusLabel = statusLabel,
            statusTone = statusTone,
        )
    }
    return entries
}

internal fun buildModelManagerSummaryText(state: ModelManagerUiState): String {
    val sizeText = ModelStorageManager.formatByteSize(state.totalStorageBytes)
    if (state.models.isEmpty()) {
        return "合計使用容量: $sizeText"
    }
    val readyCount = state.models.count { it.readiness == ModelReadiness.READY }
    val downloadingCount = state.models.count { it.downloadProgress != null }
    return buildString {
        append("合計: $sizeText | 配置済み: $readyCount/${state.models.size}")
        if (downloadingCount > 0) {
            append(" | DL中: $downloadingCount")
        }
    }
}

internal fun buildModelManagerTocSubtitle(state: ModelManagerUiState): String {
    val sizeText = ModelStorageManager.formatByteSize(state.totalStorageBytes)
    if (state.models.isEmpty()) {
        return "現在表示中のカードをハイライト表示しています"
    }
    val readyCount = state.models.count { it.readiness == ModelReadiness.READY }
    val downloadingCount = state.models.count { it.downloadProgress != null }
    return buildString {
        append("配置済み $readyCount/${state.models.size}件・合計 $sizeText")
        if (downloadingCount > 0) {
            append("・DL中 ${downloadingCount}件")
        }
        append("（現在位置をハイライト）")
    }
}

internal fun resolveActiveModelManagerSection(
    entries: List<TocEntry>,
    scrollY: Int,
    sectionOffsets: Map<String, Int>,
    thresholdPx: Int = 80,
    isAtBottom: Boolean = false,
): String {
    val orderedIds = entries.map { it.id }
    val fallback = orderedIds.firstOrNull() ?: ModelManagerToc.SECTION_STORAGE_AND_TOKEN
    return resolveActiveTocSection(
        orderedIds = orderedIds,
        scrollY = scrollY,
        sectionOffsets = sectionOffsets,
        fallback = fallback,
        thresholdPx = thresholdPx,
        isAtBottom = isAtBottom,
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ModelManagerScreen(
    state: ModelManagerUiState,
    onRefresh: () -> Unit,
    onStartDownload: (engineId: String, sourceUrl: String, hfToken: String?) -> Unit,
    onCancelDownload: (engineId: String) -> Unit,
    onDeleteFile: (engineId: String, relativePath: String) -> Unit,
    onDeleteAllFiles: (engineId: String) -> Unit,
    onCopyPath: (path: String) -> Unit,
    onUpdateHfToken: (token: String) -> Unit = {},
    onVerifyHfToken: (token: String?) -> Unit = {},
    onOpenUrl: (url: String) -> Unit = {},
    pathCopyNotice: String = "",
    scrollState: ScrollState = rememberScrollState(),
    modifier: Modifier = Modifier,
) {
    var hfTokenInput by remember { mutableStateOf(state.savedHfToken) }
    var showTokenField by remember { mutableStateOf(false) }
    var revealTokenText by remember { mutableStateOf(false) }

    val coroutineScope = rememberCoroutineScope()
    val density = LocalDensity.current
    val sectionOffsets = remember { mutableStateMapOf<String, Int>() }
    var viewportTopY by remember { mutableFloatStateOf(0f) }
    var showTocSheet by remember { mutableStateOf(false) }

    val thresholdPx = with(density) { 48.dp.roundToPx() }
    val floatingPillTriggerPx = with(density) { 96.dp.roundToPx() }

    val tocEntries = remember(state, hfTokenInput) {
        buildModelManagerTocEntries(
            state = state,
            hasTokenInput = ModelStorageManager.normalizeHfToken(hfTokenInput).isNotEmpty(),
        )
    }
    val tocEntryIds = remember(tocEntries) { tocEntries.map { it.id }.toSet() }
    LaunchedEffect(tocEntryIds) {
        sectionOffsets.keys.retainAll(tocEntryIds)
    }

    val activeSectionId by remember(tocEntries, thresholdPx, floatingPillTriggerPx) {
        derivedStateOf {
            val maxScroll = scrollState.maxValue
            val isAtBottom = maxScroll > floatingPillTriggerPx && scrollState.value >= maxScroll - 2
            resolveActiveModelManagerSection(
                entries = tocEntries,
                scrollY = scrollState.value,
                sectionOffsets = sectionOffsets,
                thresholdPx = thresholdPx,
                isAtBottom = isAtBottom,
            )
        }
    }
    val activeEntry = remember(tocEntries, activeSectionId) {
        tocEntries.firstOrNull { it.id == activeSectionId } ?: tocEntries.first()
    }
    val showFloatingToc by remember(floatingPillTriggerPx) {
        derivedStateOf { scrollState.value > floatingPillTriggerPx }
    }

    fun Modifier.registerModelSection(sectionId: String): Modifier =
        this.onGloballyPositioned { coords ->
            val unscrolledY = (coords.positionInRoot().y - viewportTopY + scrollState.value)
                .roundToInt()
                .coerceAtLeast(0)
            sectionOffsets[sectionId] = unscrolledY
        }

    LaunchedEffect(state.savedHfToken) {
        if (ModelStorageManager.normalizeHfToken(hfTokenInput) != state.savedHfToken) {
            hfTokenInput = state.savedHfToken
        }
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .onGloballyPositioned { coords ->
                viewportTopY = coords.positionInRoot().y
            },
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(scrollState)
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "モデル管理・ダウンロード",
                    style = MaterialTheme.typography.headlineSmall,
                    modifier = Modifier.weight(1f),
                )
                OutlinedButton(onClick = { showTocSheet = true }) {
                    Text("☰ 目次")
                }
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = buildModelManagerSummaryText(state),
                    style = MaterialTheme.typography.bodySmall,
                    fontFamily = FontFamily.Monospace,
                    modifier = Modifier.weight(1f),
                )
                OutlinedButton(onClick = onRefresh) {
                    Text("再スキャン")
                }
            }

            // Storage root & optional HF token card
            Card(
                modifier = Modifier
                    .fillMaxWidth()
                    .registerModelSection(ModelManagerToc.SECTION_STORAGE_AND_TOKEN),
            ) {
                Column(
                    modifier = Modifier.padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text("モデル保存ルートパス", style = MaterialTheme.typography.labelLarge)
                    Text(
                        text = state.modelsRootPath,
                        fontFamily = FontFamily.Monospace,
                        style = MaterialTheme.typography.bodySmall,
                    )
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        OutlinedButton(onClick = { onCopyPath(state.modelsRootPath) }) {
                            Text("ルートパスをコピー")
                        }
                        FilterChip(
                            selected = showTokenField || hfTokenInput.isNotBlank(),
                            onClick = { showTokenField = !showTokenField },
                            label = { Text(if (hfTokenInput.isNotBlank()) "HFトークン保存済み" else "HFトークン設定 (任意)") },
                        )
                        if (hfTokenInput.isNotBlank()) {
                            OutlinedButton(
                                onClick = { onVerifyHfToken(hfTokenInput) },
                                enabled = !state.isVerifyingToken,
                            ) {
                                Text(if (state.isVerifyingToken) "確認中..." else "トークン確認")
                            }
                        }
                    }
                    if (showTokenField) {
                        OutlinedTextField(
                            value = hfTokenInput,
                            onValueChange = {
                                hfTokenInput = it
                                onUpdateHfToken(it)
                            },
                            label = { Text("Hugging Face Access Token (端末内に自動保存)") },
                            placeholder = { Text("hf_...") },
                            singleLine = true,
                            visualTransformation = if (revealTokenText) VisualTransformation.None else PasswordVisualTransformation(),
                            modifier = Modifier.fillMaxWidth(),
                        )
                        Text(
                            text = "Gatedモデル (Phonon等) には ①モデルページでの利用規約同意 と ②Fine-grainedトークンの「Read access to contents of all public gated repos you can access」ON（またはClassic Readトークン）が必要です。",
                            style = MaterialTheme.typography.labelSmall,
                        )
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            TextButton(onClick = { revealTokenText = !revealTokenText }) {
                                Text(if (revealTokenText) "トークンを隠す" else "トークンを表示")
                            }
                            TextButton(
                                onClick = { onOpenUrl("https://huggingface.co/settings/tokens") },
                            ) {
                                Text("HFトークン設定を開く")
                            }
                            TextButton(
                                onClick = { onOpenUrl("https://huggingface.co/${ModelStorageManager.DEFAULT_GATED_CHECK_REPO}") },
                            ) {
                                Text("Phonon同意ページを開く")
                            }
                            TextButton(
                                onClick = { onOpenUrl("https://huggingface.co/${ModelStorageManager.NEUTTS_DEFAULT_REPO}") },
                            ) {
                                Text("NeuTTS同意ページを開く")
                            }
                            if (hfTokenInput.isNotBlank()) {
                                TextButton(
                                    onClick = {
                                        hfTokenInput = ""
                                        onUpdateHfToken("")
                                    },
                                ) {
                                    Text("トークン削除", color = MaterialTheme.colorScheme.error)
                                }
                            }
                        }
                    }
                    if (state.hfTokenStatus.isNotEmpty()) {
                        Text(
                            text = state.hfTokenStatus,
                            style = MaterialTheme.typography.bodySmall,
                            color = if (state.hfTokenStatus.startsWith("エラー")) {
                                MaterialTheme.colorScheme.error
                            } else {
                                MaterialTheme.colorScheme.primary
                            },
                        )
                    }
                    if (pathCopyNotice.isNotEmpty()) {
                        Text(
                            text = pathCopyNotice,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.primary,
                        )
                    }
                }
            }

            state.models.forEach { info ->
                ManagedModelCard(
                    info = info,
                    hfToken = ModelStorageManager.normalizeHfToken(hfTokenInput).ifEmpty { null },
                    onStartDownload = onStartDownload,
                    onCancelDownload = onCancelDownload,
                    onDeleteFile = onDeleteFile,
                    onDeleteAllFiles = onDeleteAllFiles,
                    onCopyPath = onCopyPath,
                    onOpenUrl = onOpenUrl,
                    modifier = Modifier.registerModelSection(ModelManagerToc.modelSectionId(info.engineId)),
                )
            }

            // Ensure floating TOC pill at bottom-end never obscures the last card's buttons
            Spacer(modifier = Modifier.height(72.dp))
        }

        if (showFloatingToc) {
            FloatingTocPill(
                activeShortLabel = activeEntry.shortLabel,
                onClick = { showTocSheet = true },
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .padding(end = 16.dp, bottom = 16.dp),
            )
        }

        if (showTocSheet) {
            SectionTocBottomSheet(
                title = "モデル管理 目次（タップでジャンプ）",
                subtitle = buildModelManagerTocSubtitle(state),
                entries = tocEntries,
                activeEntryId = activeSectionId,
                onSelectEntry = { targetId ->
                    showTocSheet = false
                    val targetY = sectionOffsets[targetId] ?: 0
                    coroutineScope.launch {
                        scrollState.animateScrollTo(targetY.coerceAtLeast(0))
                    }
                },
                onDismiss = { showTocSheet = false },
                footerContent = {
                    OutlinedButton(
                        onClick = {
                            showTocSheet = false
                            onRefresh()
                        },
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text("↻ モデル一覧を再スキャン")
                    }
                },
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ManagedModelCard(
    info: ManagedModelInfo,
    hfToken: String?,
    onStartDownload: (engineId: String, sourceUrl: String, hfToken: String?) -> Unit,
    onCancelDownload: (engineId: String) -> Unit,
    onDeleteFile: (engineId: String, relativePath: String) -> Unit,
    onDeleteAllFiles: (engineId: String) -> Unit,
    onCopyPath: (path: String) -> Unit,
    onOpenUrl: (url: String) -> Unit = {},
    modifier: Modifier = Modifier,
) {
    var sourceInput by remember(info.engineId) { mutableStateOf(info.defaultSourceUrl) }
    var filesExpanded by remember(info.engineId) { mutableStateOf(true) }

    val isDownloading = info.downloadProgress != null
    val badgeColor = when {
        isDownloading -> MaterialTheme.colorScheme.primaryContainer
        info.readiness == ModelReadiness.READY -> MaterialTheme.colorScheme.secondaryContainer
        info.readiness == ModelReadiness.INCOMPLETE -> MaterialTheme.colorScheme.tertiaryContainer
        else -> MaterialTheme.colorScheme.surfaceVariant
    }
    val badgeText = if (isDownloading) {
        "ダウンロード中"
    } else {
        info.readiness.label
    }

    Card(modifier = modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = info.displayName,
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.weight(1f),
                )
                Surface(
                    color = badgeColor,
                    shape = RoundedCornerShape(6.dp),
                ) {
                    Text(
                        text = badgeText,
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                    )
                }
            }

            Text(
                text = "状態: ${info.readinessNote}",
                style = MaterialTheme.typography.bodySmall,
            )

            // Storage path & total size
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(
                        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f),
                        shape = RoundedCornerShape(8.dp),
                    )
                    .padding(8.dp),
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "保存パス: ${info.storageDirPath}",
                        fontFamily = FontFamily.Monospace,
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Text(
                        text = "容量: ${ModelStorageManager.formatByteSize(info.totalSizeBytes)} (${info.files.size} ファイル)",
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.SemiBold,
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
            }

            // Download source input
            OutlinedTextField(
                value = sourceInput,
                onValueChange = { sourceInput = it },
                label = { Text("取得元 (Hugging Face リポID / .zip URL / 直接URL)") },
                singleLine = true,
                enabled = !isDownloading,
                modifier = Modifier.fillMaxWidth(),
            )
            Text(
                text = info.sourceHint,
                style = MaterialTheme.typography.labelSmall,
            )

            // Active download progress
            val prog = info.downloadProgress
            if (prog != null) {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    if (prog.isIndeterminate) {
                        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    } else {
                        LinearProgressIndicator(
                            progress = { prog.fraction },
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                    val pct = (prog.fraction * 100f).toInt()
                    val sizeLine = if (prog.totalBytes > 0L) {
                        "${ModelStorageManager.formatByteSize(prog.bytesDownloaded)} / ${ModelStorageManager.formatByteSize(prog.totalBytes)} ($pct%)"
                    } else {
                        "${ModelStorageManager.formatByteSize(prog.bytesDownloaded)} 受信済み"
                    }
                    Text(
                        text = "[${prog.completedFiles}/${prog.totalFiles}] ${prog.currentFile} — $sizeLine",
                        fontFamily = FontFamily.Monospace,
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
            }

            if (info.lastMessage.isNotEmpty() && !isDownloading) {
                Text(
                    text = info.lastMessage,
                    color = if (info.lastMessage.startsWith("エラー")) {
                        MaterialTheme.colorScheme.error
                    } else {
                        MaterialTheme.colorScheme.primary
                    },
                    style = MaterialTheme.typography.bodySmall,
                )
            }

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                if (isDownloading) {
                    OutlinedButton(onClick = { onCancelDownload(info.engineId) }) {
                        Text("ダウンロード中止")
                    }
                } else {
                    Button(
                        onClick = { onStartDownload(info.engineId, sourceInput, hfToken) },
                        enabled = sourceInput.isNotBlank(),
                    ) {
                        Text("ダウンロード")
                    }
                }
                OutlinedButton(onClick = { onCopyPath(info.storageDirPath) }) {
                    Text("パスコピー")
                }
                val parsedRepo = ModelStorageManager.parseHuggingFaceRepo(sourceInput)
                if (parsedRepo != null) {
                    TextButton(onClick = { onOpenUrl("https://huggingface.co/$parsedRepo") }) {
                        Text("HFページを開く")
                    }
                }
                if (info.files.isNotEmpty()) {
                    TextButton(onClick = { filesExpanded = !filesExpanded }) {
                        Text(if (filesExpanded) "ファイル一覧を隠す" else "ファイル一覧 (${info.files.size})")
                    }
                    TextButton(
                        onClick = { onDeleteAllFiles(info.engineId) },
                        enabled = !isDownloading,
                    ) {
                        Text("全削除", color = MaterialTheme.colorScheme.error)
                    }
                }
            }

            // Detailed file list (filename, size, modified date, individual delete button)
            if (filesExpanded && info.files.isNotEmpty()) {
                HorizontalDivider()
                Text(
                    text = "配置済みファイル一覧 (${info.files.size}件)",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.SemiBold,
                )
                info.files.forEach { fileEntry ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 2.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = fileEntry.relativePath,
                                fontFamily = FontFamily.Monospace,
                                style = MaterialTheme.typography.bodySmall,
                                fontWeight = FontWeight.Medium,
                            )
                            Text(
                                text = "${ModelStorageManager.formatByteSize(fileEntry.sizeBytes)}  |  更新: ${formatFileDate(fileEntry.lastModifiedMs)}",
                                fontFamily = FontFamily.Monospace,
                                style = MaterialTheme.typography.labelSmall,
                            )
                        }
                        TextButton(
                            onClick = { onDeleteFile(info.engineId, fileEntry.relativePath) },
                            enabled = !isDownloading,
                        ) {
                            Text("削除", color = MaterialTheme.colorScheme.error)
                        }
                    }
                }
            }
        }
    }
}

private fun formatFileDate(epochMs: Long): String {
    if (epochMs <= 0L) return "-"
    val sdf = SimpleDateFormat("yyyy/MM/dd HH:mm", Locale.getDefault())
    return sdf.format(Date(epochMs))
}
