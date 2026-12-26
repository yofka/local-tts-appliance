package com.wearai.localtts.server.ui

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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import com.wearai.localtts.server.model.ManagedModelInfo
import com.wearai.localtts.server.model.ModelManagerUiState
import com.wearai.localtts.server.model.ModelReadiness
import com.wearai.localtts.server.model.ModelStorageManager
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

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
    modifier: Modifier = Modifier,
) {
    var hfTokenInput by remember { mutableStateOf(state.savedHfToken) }
    var showTokenField by remember { mutableStateOf(false) }
    var revealTokenText by remember { mutableStateOf(false) }

    LaunchedEffect(state.savedHfToken) {
        if (ModelStorageManager.normalizeHfToken(hfTokenInput) != state.savedHfToken) {
            hfTokenInput = state.savedHfToken
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(16.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "モデル管理・ダウンロード",
                    style = MaterialTheme.typography.headlineSmall,
                )
                Text(
                    text = "合計使用容量: ${ModelStorageManager.formatByteSize(state.totalStorageBytes)}",
                    style = MaterialTheme.typography.bodySmall,
                    fontFamily = FontFamily.Monospace,
                )
            }
            OutlinedButton(onClick = onRefresh) {
                Text("再スキャン")
            }
        }

        // Storage root & optional HF token card
        Card(modifier = Modifier.fillMaxWidth()) {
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
            )
        }

        Spacer(modifier = Modifier.height(16.dp))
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

    Card(modifier = Modifier.fillMaxWidth()) {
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
