package com.wearai.localtts.server.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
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
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.wearai.localtts.server.client.LoopbackTesterUiState
import com.wearai.localtts.server.client.LoopbackTtsTester
import com.wearai.localtts.server.client.QualityRating
import com.wearai.localtts.server.client.RecordedAudioPlayer
import com.wearai.localtts.server.client.ReplayPlayerState
import com.wearai.localtts.server.client.TtsTestRunRecord
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

enum class AudioSortMode(val label: String) {
    NEWEST("最新順"),
    FASTEST_PLAYBACK("再生開始が速い順"),
    LOWEST_RTF("RTF順"),
}

private enum class QuickFilter(val label: String) {
    ALL("すべて"),
    FAVORITES("★ お気に入り"),
    GOOD("👍 良い"),
    BAD("👎 要改善"),
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun AudioHistoryScreen(
    testerState: LoopbackTesterUiState,
    onPlayRun: (runId: Long, startFraction: Float, queueIds: List<Long>) -> Unit,
    onTogglePlayPause: () -> Unit,
    onSeekTo: (fraction: Float) -> Unit,
    onSetSpeed: (speed: Float) -> Unit,
    onSetContinuousPlay: (enabled: Boolean) -> Unit,
    onPlayNext: () -> Unit,
    onPlayPrevious: () -> Unit,
    onStopReplay: () -> Unit,
    onToggleFavorite: (runId: Long) -> Unit,
    onSetQualityRating: (runId: Long, rating: QualityRating) -> Unit,
    onUpdateMemo: (runId: Long, memo: String) -> Unit,
    onDeleteRun: (runId: Long) -> Unit,
    onShareWav: (runId: Long) -> Unit,
    onSaveWav: (runId: Long) -> Unit,
    onOpenTimeline: (runId: Long) -> Unit,
    onReuseScript: (text: String) -> Unit,
    onClearHistory: (keepFavorites: Boolean) -> Unit,
    onJumpToDashboard: () -> Unit,
    exportNotice: String = "",
    modifier: Modifier = Modifier,
) {
    var searchQuery by remember { mutableStateOf("") }
    var quickFilter by remember { mutableStateOf(QuickFilter.ALL) }
    var selectedEngineFilter by remember { mutableStateOf<String?>(null) }
    var sortMode by remember { mutableStateOf(AudioSortMode.NEWEST) }
    var abSlotAId by remember { mutableStateOf<Long?>(null) }
    var abSlotBId by remember { mutableStateOf<Long?>(null) }

    val availableEngines = remember(testerState.history) {
        testerState.history
            .map { it.engineLabel.substringBefore(" (").trim() }
            .filter { it.isNotEmpty() }
            .distinct()
    }

    val filteredHistory = remember(
        testerState.history,
        searchQuery,
        quickFilter,
        selectedEngineFilter,
        sortMode,
    ) {
        val q = searchQuery.trim().lowercase()
        val base = testerState.history.filter { rec ->
            val matchesQuery = q.isEmpty() ||
                rec.text.lowercase().contains(q) ||
                rec.engineLabel.lowercase().contains(q) ||
                rec.memo.lowercase().contains(q)
            val matchesQuick = when (quickFilter) {
                QuickFilter.ALL -> true
                QuickFilter.FAVORITES -> rec.isFavorite
                QuickFilter.GOOD -> rec.qualityRating == QualityRating.GOOD
                QuickFilter.BAD -> rec.qualityRating == QualityRating.BAD
            }
            val matchesEngine = selectedEngineFilter == null ||
                rec.engineLabel.substringBefore(" (").trim() == selectedEngineFilter
            matchesQuery && matchesQuick && matchesEngine
        }
        when (sortMode) {
            AudioSortMode.NEWEST -> base.sortedByDescending { it.runId }
            AudioSortMode.FASTEST_PLAYBACK -> base.sortedBy { it.playbackStartMs ?: Long.MAX_VALUE }
            AudioSortMode.LOWEST_RTF -> base.sortedBy { if (it.rtf > 0.0) it.rtf else Double.MAX_VALUE }
        }
    }

    val playableQueueIds = remember(filteredHistory) {
        filteredHistory.filter { it.hasAudio }.map { it.runId }
    }

    // Suggest an automatic A/B pair when 2+ clips share the exact same script text
    val suggestedAbPair = remember(testerState.history) {
        val grouped = testerState.history
            .filter { it.hasAudio }
            .groupBy { it.text.trim() }
        grouped.values.firstOrNull { list ->
            list.map { it.engineLabel }.distinct().size >= 2
        }?.let { list ->
            val distinctByEngine = list.distinctBy { it.engineLabel }
            if (distinctByEngine.size >= 2) distinctByEngine[0] to distinctByEngine[1] else null
        }
    }

    val slotARec = testerState.history.firstOrNull { it.runId == abSlotAId }
    val slotBRec = testerState.history.firstOrNull { it.runId == abSlotBId }
    val activeRecord = testerState.history.firstOrNull { it.runId == testerState.playerState.activeRunId }

    Column(modifier = modifier.fillMaxSize()) {
        // Scrollable main content
        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 12.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(10.dp),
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
                        text = "保存: ${testerState.history.size}/${LoopbackTtsTester.MAX_HISTORY_SIZE} 件（★は自動削除保護）",
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
                if (testerState.history.isNotEmpty()) {
                    Row(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
                        TextButton(onClick = { onClearHistory(true) }) {
                            Text("★以外削除")
                        }
                        TextButton(onClick = { onClearHistory(false) }) {
                            Text("全削除")
                        }
                    }
                }
            }

            if (exportNotice.isNotEmpty()) {
                Surface(
                    color = MaterialTheme.colorScheme.secondaryContainer,
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        text = exportNotice,
                        style = MaterialTheme.typography.bodySmall,
                        modifier = Modifier.padding(10.dp),
                    )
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
                            text = "Dashboard タブの「Generate & Play」を実行すると、原稿・WAV音声・波形が端末内に自動保存され、検索・評価・波形シーク・A/B聴き比べができます。",
                            style = MaterialTheme.typography.bodyMedium,
                        )
                        Button(onClick = onJumpToDashboard) {
                            Text("Dashboard へ戻る")
                        }
                    }
                }
                return@Column
            }

            // Search, filter & sort card
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    OutlinedTextField(
                        value = searchQuery,
                        onValueChange = { searchQuery = it },
                        label = { Text("原稿・モデル・メモを検索") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        QuickFilter.entries.forEach { f ->
                            FilterChip(
                                selected = quickFilter == f,
                                onClick = { quickFilter = f },
                                label = { Text(f.label) },
                            )
                        }
                    }
                    if (availableEngines.size > 1) {
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            FilterChip(
                                selected = selectedEngineFilter == null,
                                onClick = { selectedEngineFilter = null },
                                label = { Text("全モデル") },
                            )
                            availableEngines.forEach { eng ->
                                FilterChip(
                                    selected = selectedEngineFilter == eng,
                                    onClick = {
                                        selectedEngineFilter = if (selectedEngineFilter == eng) null else eng
                                    },
                                    label = { Text(eng) },
                                )
                            }
                        }
                    }
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        AudioSortMode.entries.forEach { mode ->
                            FilterChip(
                                selected = sortMode == mode,
                                onClick = { sortMode = mode },
                                label = { Text(mode.label) },
                            )
                        }
                    }
                }
            }

            // A/B Comparison Bar (active or auto-suggested)
            if (slotARec != null || slotBRec != null) {
                AbComparisonCard(
                    slotA = slotARec,
                    slotB = slotBRec,
                    playerState = testerState.playerState,
                    isBusy = testerState.isBusy,
                    onPlaySlot = { rec, startFraction ->
                        val abQueue = listOfNotNull(slotARec?.runId, slotBRec?.runId)
                        onPlayRun(rec.runId, startFraction, abQueue)
                    },
                    onClear = {
                        abSlotAId = null
                        abSlotBId = null
                    },
                )
            } else if (suggestedAbPair != null) {
                Surface(
                    color = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.6f),
                    shape = RoundedCornerShape(10.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 8.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "同原稿の別モデル音声あり (${suggestedAbPair.first.engineLabel} vs ${suggestedAbPair.second.engineLabel})",
                            style = MaterialTheme.typography.bodySmall,
                            modifier = Modifier.weight(1f),
                        )
                        TextButton(
                            onClick = {
                                abSlotAId = suggestedAbPair.first.runId
                                abSlotBId = suggestedAbPair.second.runId
                            },
                        ) {
                            Text("A/B比較へセット")
                        }
                    }
                }
            }

            if (filteredHistory.isEmpty()) {
                Text(
                    text = "条件に一致する音声はありません。",
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.padding(vertical = 8.dp),
                )
            }

            filteredHistory.forEach { rec ->
                val isActive = testerState.playerState.activeRunId == rec.runId
                val isPlaying = isActive && testerState.playerState.isPlaying
                val progress = if (isActive) testerState.playerState.progressFraction else 0f

                AudioHistoryItemCard(
                    record = rec,
                    isActive = isActive,
                    isPlaying = isPlaying,
                    progressFraction = progress,
                    isSlotA = abSlotAId == rec.runId,
                    isSlotB = abSlotBId == rec.runId,
                    isBusy = testerState.isBusy,
                    onPlayOrPause = {
                        if (isActive) {
                            onTogglePlayPause()
                        } else {
                            onPlayRun(rec.runId, 0f, playableQueueIds)
                        }
                    },
                    onSeekFraction = { frac ->
                        if (isActive) {
                            onSeekTo(frac)
                        } else {
                            onPlayRun(rec.runId, frac, playableQueueIds)
                        }
                    },
                    onSetSlotA = { abSlotAId = if (abSlotAId == rec.runId) null else rec.runId },
                    onSetSlotB = { abSlotBId = if (abSlotBId == rec.runId) null else rec.runId },
                    onToggleFavorite = { onToggleFavorite(rec.runId) },
                    onSetQualityRating = { rating -> onSetQualityRating(rec.runId, rating) },
                    onUpdateMemo = { memo -> onUpdateMemo(rec.runId, memo) },
                    onDelete = {
                        if (abSlotAId == rec.runId) abSlotAId = null
                        if (abSlotBId == rec.runId) abSlotBId = null
                        onDeleteRun(rec.runId)
                    },
                    onShareWav = { onShareWav(rec.runId) },
                    onSaveWav = { onSaveWav(rec.runId) },
                    onOpenTimeline = { onOpenTimeline(rec.runId) },
                    onReuseScript = { onReuseScript(rec.text) },
                )
            }

            Spacer(modifier = Modifier.height(12.dp))
        }

        // Sticky Bottom Waveform Mini-Player
        if (activeRecord != null) {
            StickyWaveformMiniPlayer(
                record = activeRecord,
                playerState = testerState.playerState,
                onTogglePlayPause = onTogglePlayPause,
                onSeekTo = onSeekTo,
                onSetSpeed = onSetSpeed,
                onSetContinuousPlay = onSetContinuousPlay,
                onPlayNext = onPlayNext,
                onPlayPrevious = onPlayPrevious,
                onStop = onStopReplay,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AbComparisonCard(
    slotA: TtsTestRunRecord?,
    slotB: TtsTestRunRecord?,
    playerState: ReplayPlayerState,
    isBusy: Boolean,
    onPlaySlot: (TtsTestRunRecord, Float) -> Unit,
    onClear: () -> Unit,
) {
    val playingA = slotA != null && playerState.activeRunId == slotA.runId && playerState.isPlaying
    val playingB = slotB != null && playerState.activeRunId == slotB.runId && playerState.isPlaying

    Card(
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.45f),
        ),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "A / B 聴き比べバー",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                )
                TextButton(onClick = onClear) {
                    Text("解除")
                }
            }
            Text(
                text = "A: " + (slotA?.let { "#${it.runId} ${it.engineLabel} (再生 ${it.playbackStartMs ?: "-"}ms / RTF ${"%.2f".format(it.rtf)})" } ?: "未選択"),
                fontFamily = FontFamily.Monospace,
                style = MaterialTheme.typography.bodySmall,
            )
            Text(
                text = "B: " + (slotB?.let { "#${it.runId} ${it.engineLabel} (再生 ${it.playbackStartMs ?: "-"}ms / RTF ${"%.2f".format(it.rtf)})" } ?: "未選択"),
                fontFamily = FontFamily.Monospace,
                style = MaterialTheme.typography.bodySmall,
            )
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Button(
                    onClick = { slotA?.let { onPlaySlot(it, 0f) } },
                    enabled = slotA?.hasAudio == true && !isBusy,
                ) {
                    Text(if (playingA) "🔊 A 再生中" else "▶ A 再生")
                }
                Button(
                    onClick = { slotB?.let { onPlaySlot(it, 0f) } },
                    enabled = slotB?.hasAudio == true && !isBusy,
                ) {
                    Text(if (playingB) "🔊 B 再生中" else "▶ B 再生")
                }
                OutlinedButton(
                    onClick = {
                        if (slotA != null && slotB != null) {
                            val target = if (playerState.activeRunId == slotA.runId) slotB else slotA
                            val frac = if (playerState.isPlaying) playerState.progressFraction else 0f
                            onPlaySlot(target, frac)
                        }
                    },
                    enabled = slotA?.hasAudio == true && slotB?.hasAudio == true && !isBusy,
                ) {
                    Text("A ⇄ B 切替")
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AudioHistoryItemCard(
    record: TtsTestRunRecord,
    isActive: Boolean,
    isPlaying: Boolean,
    progressFraction: Float,
    isSlotA: Boolean,
    isSlotB: Boolean,
    isBusy: Boolean,
    onPlayOrPause: () -> Unit,
    onSeekFraction: (Float) -> Unit,
    onSetSlotA: () -> Unit,
    onSetSlotB: () -> Unit,
    onToggleFavorite: () -> Unit,
    onSetQualityRating: (QualityRating) -> Unit,
    onUpdateMemo: (String) -> Unit,
    onDelete: () -> Unit,
    onShareWav: () -> Unit,
    onSaveWav: () -> Unit,
    onOpenTimeline: () -> Unit,
    onReuseScript: () -> Unit,
) {
    var memoExpanded by remember(record.runId) { mutableStateOf(false) }
    var memoDraft by remember(record.runId, record.memo) { mutableStateOf(record.memo) }

    val timeLabel = formatTimestamp(record.createdAtMs)
    val srKhz = record.sampleRate / 1000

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
                    modifier = Modifier.weight(1f),
                )
                Text(
                    text = timeLabel,
                    fontFamily = FontFamily.Monospace,
                    style = MaterialTheme.typography.labelSmall,
                )
            }

            // Full script text box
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

            // Inline waveform preview (tap to seek & play)
            if (record.hasAudio) {
                WaveformSeekBar(
                    peaks = record.waveformPeaks,
                    progressFraction = progressFraction,
                    height = 34.dp,
                    onSeek = onSeekFraction,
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
                    text = "${statusTag}音声: ${record.totalAudioMs} ms (${srKhz} kHz) | 再生開始: ${record.playbackStartMs ?: "-"} ms | 完了: ${record.generationCompleteMs} ms | RTF: ${"%.2f".format(record.rtf)}",
                    fontFamily = FontFamily.Monospace,
                    style = MaterialTheme.typography.bodySmall,
                )
            }

            // Quick Favorite + Thumbs + Memo toggle row
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                FilterChip(
                    selected = record.isFavorite,
                    onClick = onToggleFavorite,
                    label = { Text(if (record.isFavorite) "★ お気に入り" else "☆") },
                )
                FilterChip(
                    selected = record.qualityRating == QualityRating.GOOD,
                    onClick = { onSetQualityRating(QualityRating.GOOD) },
                    label = { Text("👍") },
                )
                FilterChip(
                    selected = record.qualityRating == QualityRating.BAD,
                    onClick = { onSetQualityRating(QualityRating.BAD) },
                    label = { Text("👎") },
                )
                FilterChip(
                    selected = memoExpanded || record.memo.isNotEmpty(),
                    onClick = { memoExpanded = !memoExpanded },
                    label = {
                        Text(
                            if (record.memo.isNotEmpty()) "メモ: ${record.memo.take(12)}" else "+ メモ",
                        )
                    },
                )
            }

            if (memoExpanded) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    OutlinedTextField(
                        value = memoDraft,
                        onValueChange = { memoDraft = it },
                        label = { Text("品質メモ（読み間違い・抑揚など）") },
                        singleLine = true,
                        modifier = Modifier.weight(1f),
                    )
                    Button(
                        onClick = {
                            onUpdateMemo(memoDraft)
                            memoExpanded = false
                        },
                    ) {
                        Text("保存")
                    }
                }
            }

            HorizontalDivider()

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Button(
                    onClick = onPlayOrPause,
                    enabled = record.hasAudio && !isBusy,
                ) {
                    Text(
                        when {
                            !record.hasAudio -> "音声なし"
                            isPlaying -> "⏸ 一時停止"
                            isActive -> "▶ 再開"
                            else -> "▶ 再生"
                        },
                    )
                }
                FilterChip(
                    selected = isSlotA,
                    onClick = onSetSlotA,
                    enabled = record.hasAudio,
                    label = { Text("A") },
                )
                FilterChip(
                    selected = isSlotB,
                    onClick = onSetSlotB,
                    enabled = record.hasAudio,
                    label = { Text("B") },
                )
                OutlinedButton(
                    onClick = onShareWav,
                    enabled = record.hasAudio,
                ) {
                    Text("WAV共有")
                }
                OutlinedButton(
                    onClick = onSaveWav,
                    enabled = record.hasAudio,
                ) {
                    Text("保存")
                }
                if (record.timeline != null) {
                    OutlinedButton(onClick = onOpenTimeline) {
                        Text("Timeline")
                    }
                }
                TextButton(onClick = onReuseScript) {
                    Text("再テスト")
                }
                TextButton(onClick = onDelete) {
                    Text("削除", color = MaterialTheme.colorScheme.error)
                }
            }
        }
    }
}

@Composable
private fun StickyWaveformMiniPlayer(
    record: TtsTestRunRecord,
    playerState: ReplayPlayerState,
    onTogglePlayPause: () -> Unit,
    onSeekTo: (Float) -> Unit,
    onSetSpeed: (Float) -> Unit,
    onSetContinuousPlay: (Boolean) -> Unit,
    onPlayNext: () -> Unit,
    onPlayPrevious: () -> Unit,
    onStop: () -> Unit,
) {
    Surface(
        tonalElevation = 6.dp,
        shadowElevation = 8.dp,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "#${record.runId} ${record.engineLabel} — ${record.text}",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                Text(
                    text = "${formatDuration(playerState.positionMs)} / ${formatDuration(playerState.durationMs)}",
                    fontFamily = FontFamily.Monospace,
                    style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.padding(start = 8.dp),
                )
            }

            WaveformSeekBar(
                peaks = record.waveformPeaks,
                progressFraction = playerState.progressFraction,
                height = 36.dp,
                onSeek = onSeekTo,
            )

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    OutlinedButton(onClick = onPlayPrevious) { Text("⏮") }
                    Button(onClick = onTogglePlayPause) {
                        Text(if (playerState.isPlaying) "⏸" else "▶")
                    }
                    OutlinedButton(onClick = onPlayNext) { Text("⏭") }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    FilterChip(
                        selected = playerState.continuousPlay,
                        onClick = { onSetContinuousPlay(!playerState.continuousPlay) },
                        label = { Text("連続") },
                    )
                    FilterChip(
                        selected = playerState.speed != 1.0f,
                        onClick = {
                            val speeds = RecordedAudioPlayer.SUPPORTED_SPEEDS
                            val idx = speeds.indexOfFirst { kotlin.math.abs(it - playerState.speed) < 0.05f }
                            val next = speeds[(idx + 1) % speeds.size]
                            onSetSpeed(next)
                        },
                        label = { Text("${"%.2f".format(playerState.speed).trimEnd('0').trimEnd('.')}x") },
                    )
                    TextButton(onClick = onStop) {
                        Text("✕")
                    }
                }
            }
        }
    }
}

@Composable
private fun WaveformSeekBar(
    peaks: List<Float>,
    progressFraction: Float,
    height: Dp,
    onSeek: (Float) -> Unit,
    modifier: Modifier = Modifier,
) {
    val activeColor = MaterialTheme.colorScheme.primary
    val inactiveColor = MaterialTheme.colorScheme.outlineVariant
    val playheadColor = MaterialTheme.colorScheme.error
    val bars = remember(peaks) {
        if (peaks.isNotEmpty()) peaks else List(36) { idx ->
            0.25f + 0.55f * kotlin.math.abs(kotlin.math.sin(idx * 0.55)).toFloat()
        }
    }

    Canvas(
        modifier = modifier
            .fillMaxWidth()
            .height(height)
            .pointerInput(bars.size) {
                detectTapGestures { offset ->
                    if (size.width > 0) {
                        val frac = (offset.x / size.width.toFloat()).coerceIn(0f, 1f)
                        onSeek(frac)
                    }
                }
            },
    ) {
        val count = bars.size.coerceAtLeast(1)
        val slotW = size.width / count
        val barW = (slotW * 0.62f).coerceAtLeast(2f)
        val gap = (slotW - barW) / 2f
        val progressX = size.width * progressFraction.coerceIn(0f, 1f)
        val corner = CornerRadius(barW / 2f, barW / 2f)

        bars.forEachIndexed { idx, amp ->
            val x = idx * slotW + gap
            val barH = (size.height * amp.coerceIn(0.08f, 1f)).coerceAtLeast(4f)
            val top = (size.height - barH) / 2f
            val color = if (x + barW / 2f <= progressX) activeColor else inactiveColor
            drawRoundRect(
                color = color,
                topLeft = Offset(x, top),
                size = Size(barW, barH),
                cornerRadius = corner,
            )
        }

        if (progressFraction > 0f) {
            drawLine(
                color = playheadColor,
                start = Offset(progressX, 0f),
                end = Offset(progressX, size.height),
                strokeWidth = 3f,
            )
        }
    }
}

private fun formatTimestamp(epochMs: Long): String {
    if (epochMs <= 0L) return "--:--"
    val sdf = SimpleDateFormat("HH:mm:ss", Locale.getDefault())
    return sdf.format(Date(epochMs))
}

private fun formatDuration(ms: Long): String {
    val totalSec = (ms / 1_000L).coerceAtLeast(0L)
    val min = totalSec / 60L
    val sec = totalSec % 60L
    return "%d:%02d".format(min, sec)
}
