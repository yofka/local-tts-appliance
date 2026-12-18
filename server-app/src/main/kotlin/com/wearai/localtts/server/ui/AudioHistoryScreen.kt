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
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.wearai.localtts.server.client.LoopbackTesterUiState
import com.wearai.localtts.server.client.LoopbackTtsTester
import com.wearai.localtts.server.client.TtsTestRunRecord
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun AudioHistoryScreen(
    testerState: LoopbackTesterUiState,
    onReplayRun: (runId: Long) -> Unit,
    onStopReplay: () -> Unit,
    onOpenTimeline: (runId: Long) -> Unit,
    onReuseScript: (text: String) -> Unit,
    onClearHistory: () -> Unit,
    onJumpToDashboard: () -> Unit,
    modifier: Modifier = Modifier,
) {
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
                    text = "生成音声 & 原稿リスト",
                    style = MaterialTheme.typography.headlineSmall,
                )
                Text(
                    text = "保存中: ${testerState.history.size}/${LoopbackTtsTester.MAX_HISTORY_SIZE} 件 — 原稿の全文確認と音声の再再生",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            if (testerState.history.isNotEmpty()) {
                TextButton(onClick = onClearHistory) {
                    Text("全削除")
                }
            }
        }

        if (testerState.history.isEmpty()) {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        text = "生成された音声がまだありません。",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    Text(
                        text = "Dashboard タブの「Generate & Play」を実行すると、読み上げ原稿と生成音声がここにリスト保存され、いつでも聞き比べできます。",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Button(onClick = onJumpToDashboard) {
                        Text("Dashboard へ戻る")
                    }
                }
            }
            return
        }

        testerState.history.forEach { rec ->
            AudioHistoryItemCard(
                record = rec,
                isPlaying = testerState.playingRunId == rec.runId,
                isBusy = testerState.isBusy,
                onReplay = { onReplayRun(rec.runId) },
                onStopReplay = onStopReplay,
                onOpenTimeline = { onOpenTimeline(rec.runId) },
                onReuseScript = { onReuseScript(rec.text) },
            )
        }

        Spacer(modifier = Modifier.height(16.dp))
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AudioHistoryItemCard(
    record: TtsTestRunRecord,
    isPlaying: Boolean,
    isBusy: Boolean,
    onReplay: () -> Unit,
    onStopReplay: () -> Unit,
    onOpenTimeline: () -> Unit,
    onReuseScript: () -> Unit,
) {
    val timeLabel = formatTimestamp(record.createdAtMs)
    val srKhz = record.sampleRate / 1000
    val pcmKb = (record.recordedPcm?.size ?: 0) / 1024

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
                    text = "#${record.runId}  ${record.engineLabel} [${record.deliveryMode.shortLabel}]",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                )
                Text(
                    text = timeLabel,
                    fontFamily = FontFamily.Monospace,
                    style = MaterialTheme.typography.labelSmall,
                )
            }

            // Full utterance script box
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(
                        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
                        shape = RoundedCornerShape(8.dp),
                    )
                    .padding(10.dp),
            ) {
                Text(
                    text = record.text,
                    style = MaterialTheme.typography.bodyMedium,
                )
            }

            if (record.error != null) {
                Text(
                    text = "Error: ${record.error}",
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodySmall,
                )
            } else {
                val statusTag = if (record.cancelled) "CANCELLED | " else ""
                Text(
                    text = "${statusTag}音声: ${record.totalAudioMs} ms (${srKhz} kHz / ${pcmKb} KB) | 再生開始: ${record.playbackStartMs ?: "-"} ms | 完了: ${record.generationCompleteMs} ms | RTF: ${"%.2f".format(record.rtf)}",
                    fontFamily = FontFamily.Monospace,
                    style = MaterialTheme.typography.bodySmall,
                )
            }

            HorizontalDivider()

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                if (isPlaying) {
                    Button(onClick = onStopReplay) {
                        Text("⏹ 再生停止")
                    }
                } else {
                    Button(
                        onClick = onReplay,
                        enabled = record.hasAudio && !isBusy,
                    ) {
                        Text(if (record.hasAudio) "▶ 音声を再生" else "音声なし")
                    }
                }
                if (record.timeline != null) {
                    OutlinedButton(onClick = onOpenTimeline) {
                        Text("Timeline 検証")
                    }
                }
                TextButton(onClick = onReuseScript) {
                    Text("この原稿を再テスト")
                }
            }
        }
    }
}

private fun formatTimestamp(epochMs: Long): String {
    val sdf = SimpleDateFormat("HH:mm:ss", Locale.getDefault())
    return sdf.format(Date(epochMs))
}
