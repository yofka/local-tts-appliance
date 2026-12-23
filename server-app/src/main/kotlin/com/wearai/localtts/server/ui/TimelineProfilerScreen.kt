package com.wearai.localtts.server.ui

import android.graphics.Paint
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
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
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.wearai.localtts.server.client.LoopbackTesterUiState
import com.wearai.localtts.server.client.TimelinePoint
import com.wearai.localtts.server.client.TimelineStage
import com.wearai.localtts.server.client.TimelineTraceBuilder
import com.wearai.localtts.server.client.TtsTimelineTrace
import com.wearai.localtts.server.service.ResourceMonitorUiState
import kotlin.math.abs
import kotlin.math.roundToLong

private enum class MarkerSlot { A, B }

private val MARKER_A_COLOR = Color(0xFFE53935)
private val MARKER_B_COLOR = Color(0xFF1E88E5)

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun TimelineProfilerScreen(
    testerState: LoopbackTesterUiState,
    resourceState: ResourceMonitorUiState = ResourceMonitorUiState(),
    onJumpToDashboard: () -> Unit,
    initialSelectedRunId: Long? = null,
    modifier: Modifier = Modifier,
) {
    val runsWithTimeline = remember(testerState.history) {
        testerState.history.filter { it.timeline != null }
    }

    var selectedRunId by remember(initialSelectedRunId, runsWithTimeline.firstOrNull()?.runId) {
        mutableStateOf(initialSelectedRunId ?: runsWithTimeline.firstOrNull()?.runId)
    }
    val activeRun = runsWithTimeline.firstOrNull { it.runId == selectedRunId }
        ?: runsWithTimeline.firstOrNull()
    val trace = activeRun?.timeline

    var zoomFactor by remember { mutableFloatStateOf(1f) }
    var activeSlot by remember { mutableStateOf(MarkerSlot.A) }
    var markerA by remember(activeRun?.runId) { mutableStateOf<TimelinePoint?>(null) }
    var markerB by remember(activeRun?.runId) { mutableStateOf<TimelinePoint?>(null) }

    LaunchedEffect(activeRun?.runId, trace) {
        if (trace != null) {
            markerA = trace.findPoint(TimelineTraceBuilder.POINT_REQ_SENT) ?: trace.points.firstOrNull()
            markerB = trace.findPoint(TimelineTraceBuilder.POINT_PLAYBACK_START)
                ?: trace.findPoint(TimelineTraceBuilder.POINT_CHUNK0_RX)
                ?: trace.findPoint(TimelineTraceBuilder.POINT_GEN_COMPLETE)
                ?: trace.points.lastOrNull()
        } else {
            markerA = null
            markerB = null
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(16.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(
            text = "TTS タイムライン・リソース検証",
            style = MaterialTheme.typography.headlineSmall,
        )
        Text(
            text = "ライブ使用リソース推移と、前処理 / 生成 / ストリーム送信 / パケット受信 / 再生のチャンクごとの階段タイムライン・任意2点間タイムラグ計測",
            style = MaterialTheme.typography.bodySmall,
        )

        // 0. Live Resource Profiler (always accessible even before a timeline run is captured)
        LiveResourceProfilerCard(resourceState = resourceState)

        if (activeRun == null || trace == null) {
            val persistedRunWithResource = testerState.history.firstOrNull { it.resourceProfile != null }
            if (persistedRunWithResource != null && persistedRunWithResource.resourceProfile != null) {
                RunResourceProfileCard(
                    runId = persistedRunWithResource.runId,
                    engineLabel = persistedRunWithResource.engineLabel,
                    generationCompleteMs = persistedRunWithResource.generationCompleteMs,
                    profile = persistedRunWithResource.resourceProfile,
                )
            }
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        text = "記録されたタイムラインがまだありません。",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    Text(
                        text = "「生成・設定」画面で「生成して再生」を実行すると、チャンクごとの処理タイミングが自動記録されます。",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Button(onClick = onJumpToDashboard) {
                        Text("生成・設定へ戻る")
                    }
                }
            }
            return
        }

        // 1. Run Selector
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                modifier = Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = "計測ラン選択 (${runsWithTimeline.size}件)",
                    style = MaterialTheme.typography.labelLarge,
                )
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    runsWithTimeline.forEach { rec ->
                        FilterChip(
                            selected = rec.runId == activeRun.runId,
                            onClick = { selectedRunId = rec.runId },
                            label = {
                                Text("#${rec.runId} ${rec.engineLabel} [${rec.deliveryMode.shortLabel}]")
                            },
                        )
                    }
                }
                Text(
                    text = "原稿: ${activeRun.text}",
                    style = MaterialTheme.typography.bodySmall,
                    maxLines = 2,
                )
                Text(
                    text = "総時間: ${trace.totalDurationMs} ms | 生成完了: ${activeRun.generationCompleteMs} ms | 再生開始: ${activeRun.playbackStartMs ?: "-"} ms | RTF: ${"%.3f".format(activeRun.rtf)}",
                    fontFamily = FontFamily.Monospace,
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }

        // 1.5 Per-run Resource Profile & Sparkline
        activeRun.resourceProfile?.let { profile ->
            RunResourceProfileCard(
                runId = activeRun.runId,
                engineLabel = activeRun.engineLabel,
                generationCompleteMs = activeRun.generationCompleteMs,
                profile = profile,
            )
        }

        // 2. 2-Point Time Lag Inspector (Marker A <-> Marker B)
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                modifier = Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = "2点間タイムラグ計測 (A ↔ B)",
                    style = MaterialTheme.typography.titleMedium,
                )

                val pA = markerA
                val pB = markerB
                if (pA != null && pB != null) {
                    val absDelta = trace.deltaMs(pA, pB)
                    val signedDelta = trace.signedDeltaMs(pA, pB)
                    val signPrefix = if (signedDelta >= 0L) "+" else ""
                    Text(
                        text = "Δt = $absDelta ms   (B - A = ${signPrefix}${signedDelta} ms)",
                        style = MaterialTheme.typography.headlineSmall,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.primary,
                    )
                } else {
                    Text(
                        text = "チャートをタップするか下のイベント一覧から A / B を選択してください",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }

                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    MarkerSummaryRow(
                        badge = "A",
                        color = MARKER_A_COLOR,
                        point = pA,
                    )
                    MarkerSummaryRow(
                        badge = "B",
                        color = MARKER_B_COLOR,
                        point = pB,
                    )
                }

                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    FilterChip(
                        selected = activeSlot == MarkerSlot.A,
                        onClick = { activeSlot = MarkerSlot.A },
                        label = { Text("タップで A を移動") },
                    )
                    FilterChip(
                        selected = activeSlot == MarkerSlot.B,
                        onClick = { activeSlot = MarkerSlot.B },
                        label = { Text("タップで B を移動") },
                    )
                    OutlinedButton(
                        onClick = {
                            val tmp = markerA
                            markerA = markerB
                            markerB = tmp
                        },
                        enabled = markerA != null && markerB != null,
                    ) {
                        Text("A↔B")
                    }
                }

                Text("クイック計測プリセット", style = MaterialTheme.typography.labelMedium)
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    PresetLagChip(
                        label = "要求→再生開始",
                        trace = trace,
                        idA = TimelineTraceBuilder.POINT_REQ_SENT,
                        idB = TimelineTraceBuilder.POINT_PLAYBACK_START,
                        onSelect = { a, b ->
                            markerA = a
                            markerB = b
                        },
                    )
                    PresetLagChip(
                        label = "Prefill完了→#0受信",
                        trace = trace,
                        idA = TimelineTraceBuilder.POINT_PREFILL_END,
                        idB = TimelineTraceBuilder.POINT_CHUNK0_RX,
                        onSelect = { a, b ->
                            markerA = a
                            markerB = b
                        },
                    )
                    PresetLagChip(
                        label = "#0送信→#0受信",
                        trace = trace,
                        idA = TimelineTraceBuilder.POINT_CHUNK0_SEND_END,
                        idB = TimelineTraceBuilder.POINT_CHUNK0_RX,
                        onSelect = { a, b ->
                            markerA = a
                            markerB = b
                        },
                    )
                    PresetLagChip(
                        label = "要求→生成完了",
                        trace = trace,
                        idA = TimelineTraceBuilder.POINT_REQ_SENT,
                        idB = TimelineTraceBuilder.POINT_GEN_COMPLETE,
                        onSelect = { a, b ->
                            markerA = a
                            markerB = b
                        },
                    )
                }
            }
        }

        // 3. Staircase Gantt Chart with Time Axis Ruler
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                modifier = Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "階段タイムライン（ガントチャート）",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        listOf(1f to "1x", 2f to "2x", 4f to "4x").forEach { (factor, label) ->
                            FilterChip(
                                selected = zoomFactor == factor,
                                onClick = { zoomFactor = factor },
                                label = { Text(label) },
                            )
                        }
                    }
                }

                // Stage legend
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    TimelineStage.entries.forEach { stage ->
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(10.dp)
                                    .background(Color(stage.colorArgb), CircleShape),
                            )
                            Text(stage.shortLabel, style = MaterialTheme.typography.labelSmall)
                        }
                    }
                }

                StaircaseGanttChart(
                    trace = trace,
                    zoomFactor = zoomFactor,
                    markerA = markerA,
                    markerB = markerB,
                    onTapTimeline = { tappedMs, tappedRowIndex ->
                        val nearest = trace.nearestPoint(tappedMs, tappedRowIndex)
                        val snapThresholdMs = (trace.totalDurationMs / (18L * zoomFactor.toLong())).coerceIn(8L, 40L)
                        val chosen = if (nearest != null && abs(nearest.timeMs - tappedMs) <= snapThresholdMs) {
                            nearest
                        } else {
                            val rowName = tappedRowIndex?.let { idx -> trace.rows.getOrNull(idx)?.label } ?: "Timeline"
                            TimelinePoint(
                                id = "tap_${tappedMs}_${tappedRowIndex ?: -1}",
                                label = "任意点 ($rowName)",
                                timeMs = tappedMs,
                                stage = null,
                                rowIndex = tappedRowIndex,
                            )
                        }
                        if (activeSlot == MarkerSlot.A) {
                            markerA = chosen
                            activeSlot = MarkerSlot.B
                        } else {
                            markerB = chosen
                            activeSlot = MarkerSlot.A
                        }
                    },
                )

                Text(
                    text = "ヒント: チャート上をタップすると ${if (activeSlot == MarkerSlot.A) "マーカーA (赤)" else "マーカーB (青)"} を配置します（横スクロール・ズーム対応）。",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }

        // 4. Pinpoint Event List
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(
                modifier = Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Text(
                    text = "記録イベント一覧 (${trace.points.size}点) — 任意の2点を指定",
                    style = MaterialTheme.typography.titleMedium,
                )
                HorizontalDivider()
                trace.points.forEach { pt ->
                    val isA = markerA?.id == pt.id
                    val isB = markerB?.id == pt.id
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 2.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Row(
                            modifier = Modifier.weight(1f),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(8.dp)
                                    .background(
                                        color = pt.stage?.let { Color(it.colorArgb) } ?: Color.Gray,
                                        shape = CircleShape,
                                    ),
                            )
                            Text(
                                text = "%5d ms".format(pt.timeMs),
                                fontFamily = FontFamily.Monospace,
                                fontWeight = FontWeight.SemiBold,
                                style = MaterialTheme.typography.bodySmall,
                            )
                            Text(
                                text = pt.label,
                                style = MaterialTheme.typography.bodySmall,
                            )
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            FilterChip(
                                selected = isA,
                                onClick = { markerA = pt },
                                label = { Text("A") },
                            )
                            FilterChip(
                                selected = isB,
                                onClick = { markerB = pt },
                                label = { Text("B") },
                            )
                        }
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(16.dp))
    }
}

@Composable
private fun MarkerSummaryRow(
    badge: String,
    color: Color,
    point: TimelinePoint?,
) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Box(
            modifier = Modifier
                .size(18.dp)
                .background(color, CircleShape),
            contentAlignment = Alignment.Center,
        ) {
            Text(
                text = badge,
                color = Color.White,
                style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Bold,
            )
        }
        Text(
            text = if (point != null) "${point.timeMs} ms — ${point.label}" else "未選択",
            fontFamily = FontFamily.Monospace,
            style = MaterialTheme.typography.bodySmall,
        )
    }
}

@Composable
private fun PresetLagChip(
    label: String,
    trace: TtsTimelineTrace,
    idA: String,
    idB: String,
    onSelect: (TimelinePoint, TimelinePoint) -> Unit,
) {
    val pA = trace.findPoint(idA)
    val pB = trace.findPoint(idB)
    FilterChip(
        selected = false,
        enabled = pA != null && pB != null,
        onClick = {
            if (pA != null && pB != null) {
                onSelect(pA, pB)
            }
        },
        label = { Text(label) },
    )
}

@Composable
private fun StaircaseGanttChart(
    trace: TtsTimelineTrace,
    zoomFactor: Float,
    markerA: TimelinePoint?,
    markerB: TimelinePoint?,
    onTapTimeline: (tappedMs: Long, rowIndex: Int?) -> Unit,
) {
    val density = LocalDensity.current
    val rulerHeightDp = 28.dp
    val rowHeightDp = 26.dp
    val labelColumnWidthDp = 76.dp
    val baseChartWidthDp = 320.dp
    val chartWidthDp = baseChartWidthDp * zoomFactor
    val totalHeightDp = rulerHeightDp + rowHeightDp * trace.rows.size.coerceAtLeast(1) + 8.dp

    val rulerHeightPx = with(density) { rulerHeightDp.toPx() }
    val rowHeightPx = with(density) { rowHeightDp.toPx() }
    val chartWidthPx = with(density) { chartWidthDp.toPx() }
    val minBarWidthPx = with(density) { 4.dp.toPx() }
    val leftPadPx = with(density) { 8.dp.toPx() }
    val rightPadPx = with(density) { 16.dp.toPx() }
    val usableWidthPx = (chartWidthPx - leftPadPx - rightPadPx).coerceAtLeast(1f)
    val totalMs = trace.totalDurationMs.coerceAtLeast(1L)

    val gridColor = MaterialTheme.colorScheme.outlineVariant
    val onSurfaceColor = MaterialTheme.colorScheme.onSurface
    val rowAltBg = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.25f)

    val textPaint = remember(density, onSurfaceColor) {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.argb(
                (onSurfaceColor.alpha * 255).toInt(),
                (onSurfaceColor.red * 255).toInt(),
                (onSurfaceColor.green * 255).toInt(),
                (onSurfaceColor.blue * 255).toInt(),
            )
            textSize = with(density) { 10.dp.toPx() }
            typeface = android.graphics.Typeface.MONOSPACE
        }
    }
    val markerBadgePaint = remember(density) {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.WHITE
            textSize = with(density) { 10.dp.toPx() }
            typeface = android.graphics.Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }
    }

    Row(modifier = Modifier.fillMaxWidth()) {
        // Fixed left row-label column
        Column(modifier = Modifier.width(labelColumnWidthDp)) {
            Box(
                modifier = Modifier
                    .height(rulerHeightDp)
                    .fillMaxWidth(),
                contentAlignment = Alignment.CenterStart,
            ) {
                Text(
                    text = "処理行",
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.Bold,
                )
            }
            trace.rows.forEach { row ->
                Box(
                    modifier = Modifier
                        .height(rowHeightDp)
                        .fillMaxWidth(),
                    contentAlignment = Alignment.CenterStart,
                ) {
                    Text(
                        text = row.label,
                        fontFamily = FontFamily.Monospace,
                        style = MaterialTheme.typography.labelSmall,
                        maxLines = 1,
                    )
                }
            }
        }

        // Scrollable staircase canvas
        Box(
            modifier = Modifier
                .weight(1f)
                .horizontalScroll(rememberScrollState()),
        ) {
            Canvas(
                modifier = Modifier
                    .width(chartWidthDp)
                    .height(totalHeightDp)
                    .pointerInput(trace, zoomFactor, usableWidthPx) {
                        detectTapGestures { offset ->
                            val relX = (offset.x - leftPadPx).coerceIn(0f, usableWidthPx)
                            val tappedMs = ((relX / usableWidthPx) * totalMs.toFloat())
                                .roundToLong()
                                .coerceIn(0L, totalMs)
                            val rowIdx = if (offset.y >= rulerHeightPx) {
                                ((offset.y - rulerHeightPx) / rowHeightPx).toInt()
                                    .takeIf { it in trace.rows.indices }
                            } else {
                                null
                            }
                            onTapTimeline(tappedMs, rowIdx)
                        }
                    },
            ) {
                fun timeToX(ms: Long): Float =
                    leftPadPx + (ms.coerceIn(0L, totalMs).toFloat() / totalMs.toFloat()) * usableWidthPx

                // Alternating row backgrounds
                trace.rows.forEach { row ->
                    val top = rulerHeightPx + row.rowIndex * rowHeightPx
                    if (row.rowIndex % 2 == 1) {
                        drawRect(
                            color = rowAltBg,
                            topLeft = Offset(0f, top),
                            size = Size(size.width, rowHeightPx),
                        )
                    }
                    drawLine(
                        color = gridColor.copy(alpha = 0.35f),
                        start = Offset(0f, top + rowHeightPx),
                        end = Offset(size.width, top + rowHeightPx),
                        strokeWidth = 1f,
                    )
                }

                // Time-axis ruler and vertical grid lines
                val tickStepMs = chooseTickStepMs(totalMs, zoomFactor)
                var tick = 0L
                while (tick <= totalMs) {
                    val x = timeToX(tick)
                    drawLine(
                        color = gridColor.copy(alpha = 0.6f),
                        start = Offset(x, rulerHeightPx - 6f),
                        end = Offset(x, size.height),
                        strokeWidth = 1f,
                    )
                    drawContext.canvas.nativeCanvas.drawText(
                        "${tick}ms",
                        x + 2f,
                        rulerHeightPx - 9f,
                        textPaint,
                    )
                    tick += tickStepMs
                }
                drawLine(
                    color = gridColor,
                    start = Offset(0f, rulerHeightPx),
                    end = Offset(size.width, rulerHeightPx),
                    strokeWidth = 2f,
                )

                // Shaded delta band between Marker A and Marker B
                if (markerA != null && markerB != null) {
                    val x1 = timeToX(minOf(markerA.timeMs, markerB.timeMs))
                    val x2 = timeToX(maxOf(markerA.timeMs, markerB.timeMs))
                    drawRect(
                        color = Color(0xFF42A5F5).copy(alpha = 0.16f),
                        topLeft = Offset(x1, rulerHeightPx),
                        size = Size((x2 - x1).coerceAtLeast(2f), size.height - rulerHeightPx),
                    )
                }

                // Staircase stage bars
                val barVerticalPad = rowHeightPx * 0.18f
                val barHeight = (rowHeightPx - barVerticalPad * 2f).coerceAtLeast(6f)
                val corner = CornerRadius(4f, 4f)
                trace.spans.forEach { span ->
                    val top = rulerHeightPx + span.rowIndex * rowHeightPx + barVerticalPad
                    val startX = timeToX(span.startMs)
                    val endX = timeToX(span.endMs)
                    val width = (endX - startX).coerceAtLeast(minBarWidthPx)
                    drawRoundRect(
                        color = Color(span.stage.colorArgb),
                        topLeft = Offset(startX, top),
                        size = Size(width, barHeight),
                        cornerRadius = corner,
                    )
                }

                // Marker A & B vertical lines + badges
                listOf(
                    Triple(markerA, MARKER_A_COLOR, "A"),
                    Triple(markerB, MARKER_B_COLOR, "B"),
                ).forEach { (pt, color, tag) ->
                    if (pt != null) {
                        val x = timeToX(pt.timeMs)
                        drawLine(
                            color = color,
                            start = Offset(x, 0f),
                            end = Offset(x, size.height),
                            strokeWidth = 3f,
                        )
                        drawCircle(
                            color = color,
                            radius = 10f,
                            center = Offset(x, 11f),
                        )
                        drawContext.canvas.nativeCanvas.drawText(
                            tag,
                            x,
                            15f,
                            markerBadgePaint,
                        )
                    }
                }
            }
        }
    }
}

internal fun chooseTickStepMs(totalMs: Long, zoomFactor: Float): Long {
    val targetTicks = (5f * zoomFactor).coerceAtLeast(4f)
    val rawStep = totalMs.toFloat() / targetTicks
    val candidates = longArrayOf(5L, 10L, 20L, 25L, 50L, 100L, 200L, 250L, 500L, 1000L, 2000L, 5000L)
    return candidates.firstOrNull { it >= rawStep } ?: 5000L
}
