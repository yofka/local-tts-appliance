package com.wearai.localtts.server.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.wearai.localtts.server.service.AcceleratorKind
import com.wearai.localtts.server.service.ResourceFormatters
import com.wearai.localtts.server.service.ResourceLifecyclePhase
import com.wearai.localtts.server.service.ResourceMonitorUiState
import com.wearai.localtts.server.service.ResourceSample
import com.wearai.localtts.server.service.RunResourcePoint
import com.wearai.localtts.server.service.RunResourceProfile
import com.wearai.localtts.server.service.SynthesisResourceSummary
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

private val COLOR_CPU = Color(0xFF2979FF)
private val COLOR_RAM = Color(0xFF00C853)
private val COLOR_POWER = Color(0xFFFF6D00)
private val COLOR_TEMP = Color(0xFFE53935)
private val COLOR_SYNTH_BAND = Color(0xFFFF9100)
private val COLOR_NPU = Color(0xFF7C4DFF)
private val COLOR_GPU = Color(0xFF00897B)
private val COLOR_WARN = Color(0xFFF57C00)
private val COLOR_OK = Color(0xFF2E7D32)

/**
 * Pinned compact live resource monitor bar placed directly below the app TopBar.
 * Automatically appears while the server is starting/running or System TTS is loaded on demand,
 * and expands inline on tap to show sparklines, memory/CPU/thermal/power breakdown,
 * and a shortcut to the full Timeline & Resource Profiler tab.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun LiveResourceMonitorBar(
    resourceState: ResourceMonitorUiState,
    onOpenProfiler: () -> Unit,
    modifier: Modifier = Modifier,
) {
    var expanded by remember { mutableStateOf(false) }

    AnimatedVisibility(
        visible = resourceState.isVisible,
        enter = expandVertically() + fadeIn(),
        exit = shrinkVertically() + fadeOut(),
        modifier = modifier.fillMaxWidth(),
    ) {
        val sample = resourceState.current
        val isSynth = resourceState.isSynthesizing
        val isThermalWarn = isThermalElevated(sample.thermalState)
        val containerColor = when {
            isSynth -> COLOR_SYNTH_BAND.copy(alpha = 0.12f)
            isThermalWarn -> COLOR_TEMP.copy(alpha = 0.10f)
            else -> MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.65f)
        }
        val borderColor = when {
            isSynth -> COLOR_SYNTH_BAND.copy(alpha = 0.65f)
            isThermalWarn -> COLOR_TEMP.copy(alpha = 0.55f)
            else -> MaterialTheme.colorScheme.outlineVariant
        }

        Surface(
            color = containerColor,
            border = BorderStroke(1.dp, borderColor),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(modifier = Modifier.fillMaxWidth()) {
                // Compact header row (tap to expand/collapse)
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { expanded = !expanded }
                        .padding(horizontal = 12.dp, vertical = 7.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.weight(1f),
                        ) {
                            StatusIndicatorPill(
                                lifecyclePhase = resourceState.lifecyclePhase,
                                isSynthesizing = isSynth,
                            )
                            BackendBadgePill(
                                badge = resourceState.effectiveBackend.shortBadge,
                                accelerator = resourceState.effectiveBackend.actualAccelerator,
                                hasFallback = resourceState.effectiveBackend.fallbackNote != null,
                            )
                            if (resourceState.activeEngineId.isNotBlank()) {
                                Text(
                                    text = resourceState.activeEngineId,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                        Text(
                            text = if (expanded) "詳細 ▲" else "詳細 ▼",
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.primary,
                        )
                    }

                    val ramText = buildString {
                        append("RAM ")
                        append(ResourceFormatters.formatMemoryMb(sample.memoryPssMb))
                        resourceState.modelLoadDeltaMb?.let { delta ->
                            append(" (")
                            append(ResourceFormatters.formatDeltaMb(delta))
                            append(")")
                        }
                    }
                    val tempText = buildString {
                        sample.batteryTempC?.let {
                            append(ResourceFormatters.formatTempC(it))
                            append(" ")
                        }
                        append(sample.thermalState)
                    }
                    val powerText = sample.powerWatts?.let {
                        ResourceFormatters.formatPowerW(it, sample.isCharging)
                    }

                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        CompactMetricText(
                            text = String.format(Locale.US, "CPU %d%%", sample.appCpuPercent.roundToInt()),
                            color = if (sample.appCpuPercent >= 70f) COLOR_WARN else COLOR_CPU,
                        )
                        CompactMetricText(
                            text = ramText,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                        CompactMetricText(
                            text = tempText,
                            color = if (isThermalWarn) COLOR_TEMP else MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        if (powerText != null) {
                            CompactMetricText(
                                text = powerText,
                                color = COLOR_POWER,
                            )
                        }
                    }
                }

                // Inline expandable profiler drawer
                AnimatedVisibility(
                    visible = expanded,
                    enter = expandVertically() + fadeIn(),
                    exit = shrinkVertically() + fadeOut(),
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = 12.dp, end = 12.dp, bottom = 10.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        HorizontalDivider()

                        ResourceLiveSparklineChart(
                            samples = resourceState.history,
                            chartHeight = 68.dp,
                            showPowerAndTemp = false,
                        )

                        ResourceDetailBreakdown(resourceState = resourceState)

                        val summary = resourceState.activeOrLastSynthesis
                        if (summary != null) {
                            SynthesisPeakBanner(summary = summary)
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.End,
                        ) {
                            OutlinedButton(
                                onClick = {
                                    expanded = false
                                    onOpenProfiler()
                                },
                            ) {
                                Text("計測タブで詳しく見る")
                            }
                        }
                    }
                }
            }
        }
    }
}

/**
 * Full-detail live resource profiler card displayed at the top of [TimelineProfilerScreen].
 */
@Composable
fun LiveResourceProfilerCard(
    resourceState: ResourceMonitorUiState,
    modifier: Modifier = Modifier,
) {
    Card(modifier = modifier.fillMaxWidth()) {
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
                    text = "ライブリソース推移（直近60秒）",
                    style = MaterialTheme.typography.titleMedium,
                )
                StatusIndicatorPill(
                    lifecyclePhase = resourceState.lifecyclePhase,
                    isSynthesizing = resourceState.isSynthesizing,
                )
            }

            if (!resourceState.isVisible && resourceState.history.isEmpty()) {
                Text(
                    text = "サーバー停止中（または System TTS 未ロード）です。サーバーを起動すると、CPU・メモリ増分・発熱・消費電力の推移がリアルタイム記録されます。",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                val last = resourceState.lastSynthesisSummary
                if (last != null) {
                    SynthesisPeakBanner(summary = last)
                }
                return@Column
            }

            ResourceLiveSparklineChart(
                samples = resourceState.history,
                chartHeight = 104.dp,
                showPowerAndTemp = true,
            )

            ResourceDetailBreakdown(resourceState = resourceState)

            val summary = resourceState.activeOrLastSynthesis
            if (summary != null) {
                SynthesisPeakBanner(summary = summary)
            }
        }
    }
}

/**
 * Per-run resource peak & time-series chart card displayed for a selected [TtsTestRunRecord].
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun RunResourceProfileCard(
    runId: Long,
    engineLabel: String,
    generationCompleteMs: Long,
    profile: RunResourceProfile,
    modifier: Modifier = Modifier,
) {
    val s = profile.summary
    Card(modifier = modifier.fillMaxWidth()) {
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
                    text = "ラン #$runId 生成中リソース推移・ピーク",
                    style = MaterialTheme.typography.titleMedium,
                )
                if (s.effectiveBackendBadge.isNotBlank()) {
                    Surface(
                        shape = RoundedCornerShape(6.dp),
                        color = MaterialTheme.colorScheme.secondaryContainer,
                    ) {
                        Text(
                            text = s.effectiveBackendBadge,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                        )
                    }
                }
            }

            Text(
                text = "エンジン: $engineLabel | 実効: ${s.effectiveBackendLabel.ifBlank { "-" }}${s.fallbackNote?.let { " ($it)" }.orEmpty()}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                MetricChip(
                    label = "CPU最大/平均",
                    value = String.format(Locale.US, "%d%% / %d%% (%.1fc)", s.peakCpuPercent.roundToInt(), s.avgCpuPercent.roundToInt(), s.peakActiveCores),
                    accent = COLOR_CPU,
                )
                MetricChip(
                    label = "RAM最大 (増分)",
                    value = "${ResourceFormatters.formatMemoryMb(s.peakPssMb)} (${ResourceFormatters.formatDeltaMb(s.deltaPssMb)})",
                    accent = COLOR_RAM,
                )
                MetricChip(
                    label = "Native PSS最大",
                    value = ResourceFormatters.formatMemoryMb(s.peakNativePssMb),
                    accent = MaterialTheme.colorScheme.primary,
                )
                MetricChip(
                    label = "スレッド最大",
                    value = "${s.peakThreadCount}",
                    accent = MaterialTheme.colorScheme.onSurface,
                )
                MetricChip(
                    label = "温度 / 発熱",
                    value = "${ResourceFormatters.formatTempC(s.peakTempC)} (${s.thermalState})",
                    accent = if (isThermalElevated(s.thermalState)) COLOR_TEMP else MaterialTheme.colorScheme.onSurface,
                )
                if (s.peakPowerWatts != null) {
                    MetricChip(
                        label = "消費電力最大",
                        value = ResourceFormatters.formatPowerW(s.peakPowerWatts),
                        accent = COLOR_POWER,
                    )
                }
            }

            if (profile.points.size >= 2) {
                RunResourcePointsChart(
                    points = profile.points,
                    totalDurationMs = maxOf(generationCompleteMs, s.durationMs, profile.points.last().offsetMs, 1L),
                )
            } else {
                Text(
                    text = "サンプル数: ${s.sampleCount}（短時間生成のためピーク値のみ記録）",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ResourceDetailBreakdown(resourceState: ResourceMonitorUiState) {
    val s = resourceState.current
    val backend = resourceState.effectiveBackend
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(
            text = buildString {
                append("実効バックエンド: ")
                append(backend.displayLabel)
                if (backend.fallbackNote != null) {
                    append(" [注意: ")
                    append(backend.fallbackNote)
                    append("]")
                }
            },
            style = MaterialTheme.typography.bodySmall,
            fontWeight = FontWeight.SemiBold,
            color = if (backend.fallbackNote != null) COLOR_WARN else MaterialTheme.colorScheme.onSurface,
        )
        if (backend.rawDiagnostics.isNotBlank()) {
            Text(
                text = "診断: ${backend.rawDiagnostics}",
                fontFamily = FontFamily.Monospace,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
        }

        Text(
            text = String.format(
                Locale.US,
                "CPU: %d%% (%.2f / %d コア) | スレッド: %d",
                s.appCpuPercent.roundToInt(),
                s.activeCores,
                s.cpuCoreCount,
                s.threadCount,
            ),
            fontFamily = FontFamily.Monospace,
            style = MaterialTheme.typography.bodySmall,
        )

        val deltaNote = resourceState.modelLoadDeltaMb?.let { " (起動前比 ${ResourceFormatters.formatDeltaMb(it)})" }.orEmpty()
        Text(
            text = "アプリRAM (PSS): ${ResourceFormatters.formatMemoryMb(s.memoryPssMb)}$deltaNote",
            fontFamily = FontFamily.Monospace,
            style = MaterialTheme.typography.bodySmall,
        )
        Text(
            text = "  内訳: Native ${s.nativePssMb}MB / Dalvik ${s.dalvikPssMb}MB / Other ${s.otherPssMb}MB | NativeHeap ${s.nativeHeapMb}MB | JVM ${s.jvmHeapUsedMb}/${s.jvmHeapMaxMb}MB",
            fontFamily = FontFamily.Monospace,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        if (s.deviceTotalRamMb > 0) {
            Text(
                text = "端末RAM: 空き ${ResourceFormatters.formatMemoryMb(s.deviceAvailRamMb)} / 合計 ${ResourceFormatters.formatMemoryMb(s.deviceTotalRamMb)}",
                fontFamily = FontFamily.Monospace,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        val batteryPart = buildString {
            append("発熱: ${s.thermalState}")
            append(" | Headroom ${ResourceFormatters.formatHeadroom(s.thermalHeadroom)}")
            append(" | 温度 ${ResourceFormatters.formatTempC(s.batteryTempC)}")
            if (s.powerWatts != null || s.batteryLevelPct != null) {
                append(" | 電力 ${ResourceFormatters.formatPowerW(s.powerWatts, s.isCharging)}")
                s.batteryCurrentMa?.let { ma ->
                    append(String.format(Locale.US, " (%dmA)", abs(ma).roundToInt()))
                }
                s.batteryLevelPct?.let { pct ->
                    append(" / 電池 ${pct}%")
                }
            }
        }
        Text(
            text = batteryPart,
            fontFamily = FontFamily.Monospace,
            style = MaterialTheme.typography.labelSmall,
            color = if (isThermalElevated(s.thermalState)) COLOR_TEMP else MaterialTheme.colorScheme.onSurface,
        )
    }
}

@Composable
private fun SynthesisPeakBanner(summary: SynthesisResourceSummary) {
    val title = if (summary.inProgress) {
        "生成中ピーク (${summary.source})"
    } else {
        "直近生成ピーク (${summary.source} / ${summary.durationMs}ms)"
    }
    Surface(
        shape = RoundedCornerShape(8.dp),
        color = if (summary.inProgress) {
            COLOR_SYNTH_BAND.copy(alpha = 0.16f)
        } else {
            MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.55f)
        },
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Bold,
                color = if (summary.inProgress) COLOR_WARN else MaterialTheme.colorScheme.primary,
            )
            Text(
                text = buildString {
                    append(
                        String.format(
                            Locale.US,
                            "CPU最大 %d%% (平均 %d%%) | RAM最大 %s (%s)",
                            summary.peakCpuPercent.roundToInt(),
                            summary.avgCpuPercent.roundToInt(),
                            ResourceFormatters.formatMemoryMb(summary.peakPssMb),
                            ResourceFormatters.formatDeltaMb(summary.deltaPssMb),
                        ),
                    )
                    summary.peakTempC?.let {
                        append(" | ")
                        append(ResourceFormatters.formatTempC(it))
                    }
                    summary.peakPowerWatts?.let {
                        append(" | ")
                        append(ResourceFormatters.formatPowerW(it))
                    }
                },
                fontFamily = FontFamily.Monospace,
                style = MaterialTheme.typography.labelSmall,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ResourceLiveSparklineChart(
    samples: List<ResourceSample>,
    chartHeight: Dp,
    showPowerAndTemp: Boolean,
) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        val ramMaxMb = (samples.maxOfOrNull { it.memoryPssMb } ?: 0).coerceAtLeast(128)
        val ramScaleMax = ((ramMaxMb + 255) / 256) * 256
        val powerMaxW = (samples.mapNotNull { it.powerWatts }.maxOrNull() ?: 5f).coerceAtLeast(5f)

        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            LegendDot(color = COLOR_CPU, label = "CPU (0–100%)")
            LegendDot(color = COLOR_RAM, label = "RAM PSS (0–${ResourceFormatters.formatMemoryMb(ramScaleMax)})")
            if (showPowerAndTemp) {
                LegendDot(color = COLOR_POWER, label = String.format(Locale.US, "電力 (0–%.0fW)", powerMaxW))
            }
            LegendDot(color = COLOR_SYNTH_BAND.copy(alpha = 0.5f), label = "生成区間")
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(chartHeight)
                .background(
                    color = MaterialTheme.colorScheme.surface.copy(alpha = 0.85f),
                    shape = RoundedCornerShape(8.dp),
                )
                .padding(horizontal = 6.dp, vertical = 4.dp),
        ) {
            if (samples.size < 2) {
                Text(
                    text = "サンプリング収集中...",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.align(Alignment.Center),
                )
            } else {
                val gridColor = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f)
                Canvas(modifier = Modifier.fillMaxWidth().height(chartHeight - 8.dp)) {
                    val w = size.width
                    val h = size.height
                    val tStart = samples.first().timestampMs
                    val tEnd = samples.last().timestampMs
                    val spanMs = (tEnd - tStart).coerceAtLeast(1_000L).toFloat()

                    fun xFor(ts: Long): Float = ((ts - tStart).coerceAtLeast(0L) / spanMs).coerceIn(0f, 1f) * w

                    // Horizontal guide lines (25%, 50%, 75%)
                    listOf(0.25f, 0.5f, 0.75f).forEach { frac ->
                        val y = h * frac
                        drawLine(gridColor, Offset(0f, y), Offset(w, y), strokeWidth = 1f)
                    }

                    // Synthesis burst vertical shading bands
                    var i = 0
                    while (i < samples.size) {
                        if (samples[i].isSynthesizing) {
                            val startX = xFor(samples[i].timestampMs)
                            var j = i
                            while (j + 1 < samples.size && samples[j + 1].isSynthesizing) j++
                            val endX = maxOf(xFor(samples[j].timestampMs), startX + 4f)
                            drawRect(
                                color = COLOR_SYNTH_BAND.copy(alpha = 0.22f),
                                topLeft = Offset(startX, 0f),
                                size = Size((endX - startX).coerceAtMost(w - startX), h),
                            )
                            i = j + 1
                        } else {
                            i++
                        }
                    }

                    // RAM line
                    val ramPath = Path()
                    samples.forEachIndexed { idx, s ->
                        val x = xFor(s.timestampMs)
                        val y = h - (s.memoryPssMb.toFloat() / ramScaleMax.toFloat()).coerceIn(0f, 1f) * h
                        if (idx == 0) ramPath.moveTo(x, y) else ramPath.lineTo(x, y)
                    }
                    drawPath(
                        path = ramPath,
                        color = COLOR_RAM,
                        style = Stroke(width = 2.5f, cap = StrokeCap.Round, join = StrokeJoin.Round),
                    )

                    // Power line (optional in full profiler)
                    if (showPowerAndTemp) {
                        val powerPath = Path()
                        var started = false
                        samples.forEach { s ->
                            val pw = s.powerWatts ?: return@forEach
                            val x = xFor(s.timestampMs)
                            val y = h - (pw / powerMaxW).coerceIn(0f, 1f) * h
                            if (!started) {
                                powerPath.moveTo(x, y)
                                started = true
                            } else {
                                powerPath.lineTo(x, y)
                            }
                        }
                        if (started) {
                            drawPath(
                                path = powerPath,
                                color = COLOR_POWER,
                                style = Stroke(width = 2f, cap = StrokeCap.Round, join = StrokeJoin.Round),
                            )
                        }
                    }

                    // CPU line
                    val cpuPath = Path()
                    samples.forEachIndexed { idx, s ->
                        val x = xFor(s.timestampMs)
                        val y = h - (s.appCpuPercent / 100f).coerceIn(0f, 1f) * h
                        if (idx == 0) cpuPath.moveTo(x, y) else cpuPath.lineTo(x, y)
                    }
                    drawPath(
                        path = cpuPath,
                        color = COLOR_CPU,
                        style = Stroke(width = 3f, cap = StrokeCap.Round, join = StrokeJoin.Round),
                    )
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun RunResourcePointsChart(
    points: List<RunResourcePoint>,
    totalDurationMs: Long,
) {
    val ramMin = points.minOf { it.pssMb }
    val ramMax = points.maxOf { it.pssMb }
    val ramRange = (ramMax - ramMin).coerceAtLeast(32)
    val ramFloor = (ramMin - ramRange / 4).coerceAtLeast(0)
    val ramCeil = ramMax + ramRange / 4

    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            LegendDot(color = COLOR_CPU, label = "CPU (0–100%)")
            LegendDot(color = COLOR_RAM, label = "RAM (${ramFloor}–${ramCeil}MB)")
            Text(
                text = "時間軸: 0 → ${totalDurationMs} ms (${points.size}点)",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(84.dp)
                .background(
                    color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.35f),
                    shape = RoundedCornerShape(8.dp),
                )
                .padding(horizontal = 6.dp, vertical = 4.dp),
        ) {
            val gridColor = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f)
            Canvas(modifier = Modifier.fillMaxWidth().height(76.dp)) {
                val w = size.width
                val h = size.height
                val span = totalDurationMs.coerceAtLeast(1L).toFloat()

                listOf(0.25f, 0.5f, 0.75f).forEach { frac ->
                    val y = h * frac
                    drawLine(gridColor, Offset(0f, y), Offset(w, y), strokeWidth = 1f)
                }

                val ramPath = Path()
                val cpuPath = Path()
                points.forEachIndexed { idx, p ->
                    val x = (p.offsetMs.toFloat() / span).coerceIn(0f, 1f) * w
                    val ramNorm = ((p.pssMb - ramFloor).toFloat() / (ramCeil - ramFloor).coerceAtLeast(1).toFloat())
                        .coerceIn(0f, 1f)
                    val ramY = h - ramNorm * h
                    val cpuY = h - (p.cpuPercent / 100f).coerceIn(0f, 1f) * h
                    if (idx == 0) {
                        ramPath.moveTo(x, ramY)
                        cpuPath.moveTo(x, cpuY)
                    } else {
                        ramPath.lineTo(x, ramY)
                        cpuPath.lineTo(x, cpuY)
                    }
                }
                drawPath(ramPath, COLOR_RAM, style = Stroke(width = 2.5f, cap = StrokeCap.Round, join = StrokeJoin.Round))
                drawPath(cpuPath, COLOR_CPU, style = Stroke(width = 3f, cap = StrokeCap.Round, join = StrokeJoin.Round))
            }
        }
    }
}

@Composable
private fun StatusIndicatorPill(
    lifecyclePhase: ResourceLifecyclePhase,
    isSynthesizing: Boolean,
) {
    val (dotColor, label) = when {
        isSynthesizing -> COLOR_SYNTH_BAND to "生成中"
        lifecyclePhase == ResourceLifecyclePhase.SERVER_STARTING ||
            lifecyclePhase == ResourceLifecyclePhase.SYSTEM_TTS_LOADING -> COLOR_WARN to lifecyclePhase.label
        lifecyclePhase == ResourceLifecyclePhase.SERVER_RUNNING -> COLOR_OK to "稼働中"
        lifecyclePhase == ResourceLifecyclePhase.SYSTEM_TTS_ONDEMAND -> COLOR_CPU to "SystemTTS"
        else -> MaterialTheme.colorScheme.outline to "停止中"
    }
    Surface(
        shape = RoundedCornerShape(999.dp),
        color = dotColor.copy(alpha = 0.16f),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(7.dp)
                    .background(dotColor, CircleShape),
            )
            Text(
                text = label,
                style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Bold,
                color = dotColor,
            )
        }
    }
}

@Composable
private fun BackendBadgePill(
    badge: String,
    accelerator: AcceleratorKind,
    hasFallback: Boolean,
) {
    val color = when {
        hasFallback -> COLOR_WARN
        accelerator == AcceleratorKind.NPU -> COLOR_NPU
        accelerator == AcceleratorKind.GPU -> COLOR_GPU
        accelerator == AcceleratorKind.CPU -> COLOR_CPU
        else -> MaterialTheme.colorScheme.secondary
    }
    Surface(
        shape = RoundedCornerShape(6.dp),
        color = color.copy(alpha = 0.15f),
        border = if (hasFallback) BorderStroke(1.dp, COLOR_WARN) else null,
    ) {
        Text(
            text = if (hasFallback) "$badge!" else badge,
            style = MaterialTheme.typography.labelSmall,
            fontWeight = FontWeight.Bold,
            color = color,
            modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
        )
    }
}

@Composable
private fun CompactMetricText(text: String, color: Color) {
    Text(
        text = text,
        fontFamily = FontFamily.Monospace,
        style = MaterialTheme.typography.labelSmall,
        fontWeight = FontWeight.SemiBold,
        color = color,
    )
}

@Composable
private fun LegendDot(color: Color, label: String) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Box(
            modifier = Modifier
                .size(8.dp)
                .background(color, CircleShape),
        )
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun MetricChip(label: String, value: String, accent: Color) {
    Surface(
        shape = RoundedCornerShape(6.dp),
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.6f),
    ) {
        Column(modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)) {
            Text(
                text = label,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(
                text = value,
                fontFamily = FontFamily.Monospace,
                style = MaterialTheme.typography.bodySmall,
                fontWeight = FontWeight.SemiBold,
                color = accent,
            )
        }
    }
}

private fun isThermalElevated(thermalState: String): Boolean =
    thermalState == "MODERATE" ||
        thermalState == "SEVERE" ||
        thermalState == "CRITICAL" ||
        thermalState == "EMERGENCY" ||
        thermalState == "SHUTDOWN"
