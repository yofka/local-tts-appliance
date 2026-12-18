package com.wearai.localtts.server.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.server.client.LoopbackTesterUiState
import com.wearai.localtts.server.client.LoopbackTtsTester
import com.wearai.localtts.server.client.PlaybackDeliveryMode
import com.wearai.localtts.server.client.QualityRating
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.service.ServerUiState

private enum class DashboardTab { DASHBOARD, AUDIO_LIST, TIMELINE }

private enum class RightPaneTab { AUDIO_LIST, TIMELINE }

enum class FoldableLayoutMode(val label: String) {
    AUTO("自動"),
    TWO_PANE("2画面"),
    SINGLE_PANE("1画面"),
}

internal fun shouldUseFoldableTwoPane(widthDp: Float, mode: FoldableLayoutMode): Boolean = when (mode) {
    FoldableLayoutMode.AUTO -> widthDp >= 600f
    FoldableLayoutMode.TWO_PANE -> true
    FoldableLayoutMode.SINGLE_PANE -> false
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ServerDashboardScreen(
    state: ServerUiState,
    testerState: LoopbackTesterUiState,
    batteryOptIgnored: Boolean,
    onStartServer: (EngineLaunchParams) -> Unit,
    onStopServer: () -> Unit,
    onRunLoopbackTest: (wsUrl: String, text: String, deliveryMode: PlaybackDeliveryMode) -> Unit,
    onCancelLoopbackTest: () -> Unit,
    onClearLoopbackHistory: (keepFavorites: Boolean) -> Unit,
    onReplayRun: (runId: Long) -> Unit = {},
    onPlayRun: (runId: Long, startFraction: Float, queueIds: List<Long>) -> Unit = { id, _, _ -> onReplayRun(id) },
    onTogglePlayPause: () -> Unit = {},
    onSeekTo: (fraction: Float) -> Unit = {},
    onSetSpeed: (speed: Float) -> Unit = {},
    onSetContinuousPlay: (enabled: Boolean) -> Unit = {},
    onPlayNext: () -> Unit = {},
    onPlayPrevious: () -> Unit = {},
    onStopReplay: () -> Unit = {},
    onToggleFavorite: (runId: Long) -> Unit = {},
    onSetQualityRating: (runId: Long, rating: QualityRating) -> Unit = { _, _ -> },
    onUpdateMemo: (runId: Long, memo: String) -> Unit = { _, _ -> },
    onDeleteRun: (runId: Long) -> Unit = {},
    onShareWav: (runId: Long) -> Unit = {},
    onSaveWav: (runId: Long) -> Unit = {},
    exportNotice: String = "",
    onRequestBatteryExemption: () -> Unit,
    onRunLocalSelfTest: () -> Unit,
    selfTestLog: String,
) {
    var layoutMode by remember { mutableStateOf(FoldableLayoutMode.AUTO) }
    var activeTab by remember { mutableStateOf(DashboardTab.DASHBOARD) }
    var rightPaneTab by remember { mutableStateOf(RightPaneTab.AUDIO_LIST) }
    var timelineTargetRunId by remember { mutableStateOf<Long?>(null) }
    var draftParams by remember(state.launchParams) { mutableStateOf(state.launchParams) }
    var wsUrlInput by remember(state.port) { mutableStateOf(LoopbackTtsTester.defaultLoopbackUrl(state.port)) }
    var testTextInput by remember { mutableStateOf(LoopbackTtsTester.PRESET_UTTERANCES[1].text) }
    var deliveryMode by remember(testerState.deliveryMode) { mutableStateOf(testerState.deliveryMode) }

    val configChanged = state.isRunning && draftParams != state.launchParams
    val audioCount = testerState.history.size
    val timelineCount = testerState.history.count { it.timeline != null }

    BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
        val useTwoPane = shouldUseFoldableTwoPane(maxWidth.value, layoutMode)

        val openTimelineForRun: (Long?) -> Unit = { runId ->
            timelineTargetRunId = runId
            if (useTwoPane) {
                rightPaneTab = RightPaneTab.TIMELINE
            } else {
                activeTab = DashboardTab.TIMELINE
            }
        }
        val openAudioList: () -> Unit = {
            if (useTwoPane) {
                rightPaneTab = RightPaneTab.AUDIO_LIST
            } else {
                activeTab = DashboardTab.AUDIO_LIST
            }
        }
        val cycleLayoutMode: () -> Unit = {
            val all = FoldableLayoutMode.entries
            layoutMode = all[(all.indexOf(layoutMode) + 1) % all.size]
        }

        Scaffold(
            topBar = {
                if (useTwoPane) {
                    Surface(tonalElevation = 2.dp, modifier = Modifier.fillMaxWidth()) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 16.dp, vertical = 6.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "Local TTS Appliance (折りたたみ 2画面)",
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.SemiBold,
                            )
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    text = state.statusMessage,
                                    style = MaterialTheme.typography.bodySmall,
                                )
                                FilterChip(
                                    selected = layoutMode != FoldableLayoutMode.AUTO,
                                    onClick = cycleLayoutMode,
                                    label = { Text("表示: ${layoutMode.label}") },
                                )
                            }
                        }
                    }
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        TabRow(
                            selectedTabIndex = activeTab.ordinal,
                            modifier = Modifier.weight(1f),
                        ) {
                            Tab(
                                selected = activeTab == DashboardTab.DASHBOARD,
                                onClick = { activeTab = DashboardTab.DASHBOARD },
                                text = { Text("Dashboard") },
                            )
                            Tab(
                                selected = activeTab == DashboardTab.AUDIO_LIST,
                                onClick = { activeTab = DashboardTab.AUDIO_LIST },
                                text = {
                                    Text(
                                        if (audioCount > 0) "音声 ($audioCount)" else "音声リスト",
                                    )
                                },
                            )
                            Tab(
                                selected = activeTab == DashboardTab.TIMELINE,
                                onClick = {
                                    timelineTargetRunId = null
                                    activeTab = DashboardTab.TIMELINE
                                },
                                text = {
                                    Text(
                                        if (timelineCount > 0) "Timeline ($timelineCount)" else "Timeline",
                                    )
                                },
                            )
                        }
                        TextButton(onClick = cycleLayoutMode) {
                            Text(layoutMode.label)
                        }
                    }
                }
            },
        ) { padding ->
            if (useTwoPane) {
                Row(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(padding),
                ) {
                    // Left Pane: Generation & Server Controls
                    DashboardGeneratorPane(
                        state = state,
                        testerState = testerState,
                        batteryOptIgnored = batteryOptIgnored,
                        draftParams = draftParams,
                        onDraftParamsChange = { draftParams = it },
                        configChanged = configChanged,
                        wsUrlInput = wsUrlInput,
                        onWsUrlChange = { wsUrlInput = it },
                        testTextInput = testTextInput,
                        onTestTextChange = { testTextInput = it },
                        deliveryMode = deliveryMode,
                        onDeliveryModeChange = { deliveryMode = it },
                        onStartServer = onStartServer,
                        onStopServer = onStopServer,
                        onRunLoopbackTest = onRunLoopbackTest,
                        onCancelLoopbackTest = onCancelLoopbackTest,
                        onClearLoopbackHistory = onClearLoopbackHistory,
                        onReplayRun = onReplayRun,
                        onStopReplay = onStopReplay,
                        onOpenAudioList = openAudioList,
                        onOpenTimeline = openTimelineForRun,
                        onRequestBatteryExemption = onRequestBatteryExemption,
                        onRunLocalSelfTest = onRunLocalSelfTest,
                        selfTestLog = selfTestLog,
                        showCompactHistory = false,
                        modifier = Modifier
                            .weight(0.50f)
                            .fillMaxHeight(),
                    )

                    VerticalDivider(thickness = 1.dp)

                    // Right Pane: Generated Audio List (default) / Timeline Profiler
                    Column(
                        modifier = Modifier
                            .weight(0.50f)
                            .fillMaxHeight(),
                    ) {
                        TabRow(selectedTabIndex = rightPaneTab.ordinal) {
                            Tab(
                                selected = rightPaneTab == RightPaneTab.AUDIO_LIST,
                                onClick = { rightPaneTab = RightPaneTab.AUDIO_LIST },
                                text = {
                                    Text(
                                        if (audioCount > 0) "生成音声リスト ($audioCount)" else "生成音声リスト",
                                    )
                                },
                            )
                            Tab(
                                selected = rightPaneTab == RightPaneTab.TIMELINE,
                                onClick = {
                                    timelineTargetRunId = null
                                    rightPaneTab = RightPaneTab.TIMELINE
                                },
                                text = {
                                    Text(
                                        if (timelineCount > 0) "Timeline 検証 ($timelineCount)" else "Timeline 検証",
                                    )
                                },
                            )
                        }
                        if (rightPaneTab == RightPaneTab.AUDIO_LIST) {
                            AudioHistoryScreen(
                                testerState = testerState,
                                onPlayRun = onPlayRun,
                                onTogglePlayPause = onTogglePlayPause,
                                onSeekTo = onSeekTo,
                                onSetSpeed = onSetSpeed,
                                onSetContinuousPlay = onSetContinuousPlay,
                                onPlayNext = onPlayNext,
                                onPlayPrevious = onPlayPrevious,
                                onStopReplay = onStopReplay,
                                onToggleFavorite = onToggleFavorite,
                                onSetQualityRating = onSetQualityRating,
                                onUpdateMemo = onUpdateMemo,
                                onDeleteRun = onDeleteRun,
                                onShareWav = onShareWav,
                                onSaveWav = onSaveWav,
                                onOpenTimeline = { runId -> openTimelineForRun(runId) },
                                onReuseScript = { script -> testTextInput = script },
                                onClearHistory = onClearLoopbackHistory,
                                onJumpToDashboard = {},
                                exportNotice = exportNotice,
                                modifier = Modifier.fillMaxSize(),
                            )
                        } else {
                            TimelineProfilerScreen(
                                testerState = testerState,
                                onJumpToDashboard = { rightPaneTab = RightPaneTab.AUDIO_LIST },
                                initialSelectedRunId = timelineTargetRunId,
                                modifier = Modifier.fillMaxSize(),
                            )
                        }
                    }
                }
                return@Scaffold
            }

            if (activeTab == DashboardTab.AUDIO_LIST) {
                AudioHistoryScreen(
                    testerState = testerState,
                    onPlayRun = onPlayRun,
                    onTogglePlayPause = onTogglePlayPause,
                    onSeekTo = onSeekTo,
                    onSetSpeed = onSetSpeed,
                    onSetContinuousPlay = onSetContinuousPlay,
                    onPlayNext = onPlayNext,
                    onPlayPrevious = onPlayPrevious,
                    onStopReplay = onStopReplay,
                    onToggleFavorite = onToggleFavorite,
                    onSetQualityRating = onSetQualityRating,
                    onUpdateMemo = onUpdateMemo,
                    onDeleteRun = onDeleteRun,
                    onShareWav = onShareWav,
                    onSaveWav = onSaveWav,
                    onOpenTimeline = { runId -> openTimelineForRun(runId) },
                    onReuseScript = { script ->
                        testTextInput = script
                        activeTab = DashboardTab.DASHBOARD
                    },
                    onClearHistory = onClearLoopbackHistory,
                    onJumpToDashboard = { activeTab = DashboardTab.DASHBOARD },
                    exportNotice = exportNotice,
                    modifier = Modifier.padding(padding),
                )
                return@Scaffold
            }

            if (activeTab == DashboardTab.TIMELINE) {
                TimelineProfilerScreen(
                    testerState = testerState,
                    onJumpToDashboard = { activeTab = DashboardTab.DASHBOARD },
                    initialSelectedRunId = timelineTargetRunId,
                    modifier = Modifier.padding(padding),
                )
                return@Scaffold
            }

            DashboardGeneratorPane(
                state = state,
                testerState = testerState,
                batteryOptIgnored = batteryOptIgnored,
                draftParams = draftParams,
                onDraftParamsChange = { draftParams = it },
                configChanged = configChanged,
                wsUrlInput = wsUrlInput,
                onWsUrlChange = { wsUrlInput = it },
                testTextInput = testTextInput,
                onTestTextChange = { testTextInput = it },
                deliveryMode = deliveryMode,
                onDeliveryModeChange = { deliveryMode = it },
                onStartServer = onStartServer,
                onStopServer = onStopServer,
                onRunLoopbackTest = onRunLoopbackTest,
                onCancelLoopbackTest = onCancelLoopbackTest,
                onClearLoopbackHistory = onClearLoopbackHistory,
                onReplayRun = onReplayRun,
                onStopReplay = onStopReplay,
                onOpenAudioList = openAudioList,
                onOpenTimeline = openTimelineForRun,
                onRequestBatteryExemption = onRequestBatteryExemption,
                onRunLocalSelfTest = onRunLocalSelfTest,
                selfTestLog = selfTestLog,
                showCompactHistory = true,
                modifier = Modifier
                    .fillMaxSize()
                    .padding(padding),
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun DashboardGeneratorPane(
    state: ServerUiState,
    testerState: LoopbackTesterUiState,
    batteryOptIgnored: Boolean,
    draftParams: EngineLaunchParams,
    onDraftParamsChange: (EngineLaunchParams) -> Unit,
    configChanged: Boolean,
    wsUrlInput: String,
    onWsUrlChange: (String) -> Unit,
    testTextInput: String,
    onTestTextChange: (String) -> Unit,
    deliveryMode: PlaybackDeliveryMode,
    onDeliveryModeChange: (PlaybackDeliveryMode) -> Unit,
    onStartServer: (EngineLaunchParams) -> Unit,
    onStopServer: () -> Unit,
    onRunLoopbackTest: (wsUrl: String, text: String, deliveryMode: PlaybackDeliveryMode) -> Unit,
    onCancelLoopbackTest: () -> Unit,
    onClearLoopbackHistory: (keepFavorites: Boolean) -> Unit,
    onReplayRun: (runId: Long) -> Unit,
    onStopReplay: () -> Unit,
    onOpenAudioList: () -> Unit,
    onOpenTimeline: (runId: Long?) -> Unit,
    onRequestBatteryExemption: () -> Unit,
    onRunLocalSelfTest: () -> Unit,
    selfTestLog: String,
    showCompactHistory: Boolean,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .padding(16.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(
            text = "Local TTS Appliance (Terminal B)",
            style = MaterialTheme.typography.headlineSmall,
        )
            Text(
                text = "Status: ${state.statusMessage} | Clients: ${state.connectionCount}",
                style = MaterialTheme.typography.bodyMedium,
            )

            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("TTS Engine & Model Switcher", style = MaterialTheme.typography.titleMedium)
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        state.availableEngines.take(5).forEach { id ->
                            FilterChip(
                                selected = draftParams.engineId == id,
                                onClick = { onDraftParamsChange(draftParams.copy(engineId = id)) },
                                label = { Text(id) },
                            )
                        }
                    }

                    Text("Compute Mode (S26 Ultra)", style = MaterialTheme.typography.labelLarge)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilterChip(
                            selected = draftParams.backend == EngineBackend.QNN_HTP,
                            onClick = { onDraftParamsChange(draftParams.copy(backend = EngineBackend.QNN_HTP)) },
                            label = { Text("NPU Max (QNN HTP)") },
                        )
                        FilterChip(
                            selected = draftParams.backend == EngineBackend.CPU,
                            onClick = { onDraftParamsChange(draftParams.copy(backend = EngineBackend.CPU)) },
                            label = { Text("CPU Only (INT8)") },
                        )
                    }

                    ModelParameterPanel(
                        params = draftParams,
                        onChange = onDraftParamsChange,
                    )

                    if (state.runtimeDiagnostics.isNotEmpty()) {
                        Text(
                            text = state.runtimeDiagnostics,
                            fontFamily = FontFamily.Monospace,
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            onClick = { onStartServer(draftParams) },
                            enabled = !state.isRunning || configChanged,
                        ) { Text(if (configChanged) "Switch & Restart" else "Start Server") }
                        OutlinedButton(
                            onClick = onStopServer,
                            enabled = state.isRunning,
                        ) { Text("Stop") }
                    }
                }
            }

            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("In-App TTS Client & Latency Test", style = MaterialTheme.typography.titleMedium)
                    Text(
                        text = "Status: ${testerState.statusMessage}",
                        style = MaterialTheme.typography.bodySmall,
                    )

                    OutlinedTextField(
                        value = wsUrlInput,
                        onValueChange = onWsUrlChange,
                        label = { Text("Server WebSocket URL") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )

                    Text("Playback Mode", style = MaterialTheme.typography.labelLarge)
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        PlaybackDeliveryMode.entries.forEach { mode ->
                            FilterChip(
                                selected = deliveryMode == mode,
                                onClick = { onDeliveryModeChange(mode) },
                                label = { Text(mode.label) },
                            )
                        }
                    }

                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        LoopbackTtsTester.PRESET_UTTERANCES.forEach { preset ->
                            FilterChip(
                                selected = testTextInput == preset.text,
                                onClick = { onTestTextChange(preset.text) },
                                label = { Text(preset.label) },
                            )
                        }
                    }

                    OutlinedTextField(
                        value = testTextInput,
                        onValueChange = onTestTextChange,
                        label = { Text("Test Utterance") },
                        minLines = 2,
                        maxLines = 4,
                        modifier = Modifier.fillMaxWidth(),
                    )

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            onClick = { onRunLoopbackTest(wsUrlInput, testTextInput, deliveryMode) },
                            enabled = !testerState.isBusy && wsUrlInput.isNotBlank() && testTextInput.isNotBlank(),
                        ) { Text(if (testerState.isBusy) "Running..." else "Generate & Play") }
                        OutlinedButton(
                            onClick = onCancelLoopbackTest,
                            enabled = testerState.isBusy,
                        ) { Text("Stop / Cancel") }
                    }

                    val latest = testerState.latestRun
                    if (latest != null) {
                        HorizontalDivider()
                        Text(
                            text = "Latest [${latest.engineLabel} / ${latest.deliveryMode.shortLabel}]",
                            style = MaterialTheme.typography.labelLarge,
                            fontWeight = FontWeight.Bold,
                        )
                        if (latest.error != null) {
                            Text(
                                text = "Error: ${latest.error}",
                                color = MaterialTheme.colorScheme.error,
                                style = MaterialTheme.typography.bodySmall,
                            )
                        } else {
                            val playStartLabel = latest.playbackStartMs?.let { "$it ms" } ?: "-"
                            val firstRxLabel = latest.firstAudioRxMs?.let { "$it ms" } ?: "-"
                            Text(
                                text = "再生開始まで: $playStartLabel  |  生成完了まで: ${latest.generationCompleteMs} ms",
                                fontFamily = FontFamily.Monospace,
                                fontWeight = FontWeight.SemiBold,
                                style = MaterialTheme.typography.bodyMedium,
                            )
                            Text(
                                text = "初回PCM受信 (TTFA): $firstRxLabel | 音声長: ${latest.totalAudioMs} ms | RTF: ${"%.3f".format(latest.rtf)}",
                                fontFamily = FontFamily.Monospace,
                                style = MaterialTheme.typography.bodySmall,
                            )
                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalArrangement = Arrangement.spacedBy(4.dp),
                            ) {
                                if (latest.hasAudio) {
                                    val isPlayingLatest = testerState.playingRunId == latest.runId
                                    OutlinedButton(
                                        onClick = {
                                            if (isPlayingLatest) onStopReplay() else onReplayRun(latest.runId)
                                        },
                                        enabled = !testerState.isBusy || isPlayingLatest,
                                    ) {
                                        Text(if (isPlayingLatest) "⏹ 停止" else "▶ 再再生")
                                    }
                                }
                                if (latest.timeline != null) {
                                    OutlinedButton(
                                        onClick = { onOpenTimeline(latest.runId) },
                                    ) {
                                        Text("Timeline 検証 (${latest.timeline.rows.size} rows)")
                                    }
                                }
                            }
                        }
                    }

                    if (showCompactHistory && testerState.history.isNotEmpty()) {
                        HorizontalDivider()
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text(
                                text = "Recent History (${testerState.history.size}/${LoopbackTtsTester.MAX_HISTORY_SIZE})",
                                style = MaterialTheme.typography.labelLarge,
                            )
                            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                TextButton(onClick = onOpenAudioList) {
                                    Text("音声リストを開く")
                                }
                                TextButton(onClick = { onClearLoopbackHistory(true) }) {
                                    Text("Clear")
                                }
                            }
                        }
                        testerState.history.forEach { rec ->
                            val preview = if (rec.text.length > 18) rec.text.take(18) + "…" else rec.text
                            val tag = "${rec.engineLabel}/${rec.deliveryMode.shortLabel}"
                            val summary = if (rec.error != null) {
                                "#${rec.runId} [$tag] ERR: ${rec.error}"
                            } else if (rec.cancelled) {
                                "#${rec.runId} [$tag] CANCELLED (${rec.generationCompleteMs}ms) — $preview"
                            } else {
                                "#${rec.runId} [$tag] 再生 ${rec.playbackStartMs ?: "-"}ms / 完了 ${rec.generationCompleteMs}ms (RTF ${"%.2f".format(rec.rtf)}) — $preview"
                            }
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                            ) {
                                Text(
                                    text = summary,
                                    fontFamily = FontFamily.Monospace,
                                    style = MaterialTheme.typography.bodySmall,
                                    modifier = Modifier.weight(1f),
                                )
                                if (rec.hasAudio) {
                                    val isPlaying = testerState.playingRunId == rec.runId
                                    TextButton(
                                        onClick = { if (isPlaying) onStopReplay() else onReplayRun(rec.runId) },
                                        enabled = !testerState.isBusy || isPlaying,
                                    ) {
                                        Text(if (isPlaying) "⏹" else "▶")
                                    }
                                }
                            }
                        }
                    }
                }
            }

            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("USB / Wi-Fi Endpoints", style = MaterialTheme.typography.titleMedium)
                    if (state.telemetry.localAddresses.isEmpty()) {
                        Text("No active USB/Wi-Fi IPv4 interface detected.")
                    } else {
                        state.telemetry.localAddresses.forEach { entry ->
                            val ip = entry.substringAfter(":")
                            val iface = entry.substringBefore(":")
                            Text(
                                text = "[$iface] ws://$ip:${state.port}${TtsProtocolConstants.WS_STREAM_PATH}",
                                fontFamily = FontFamily.Monospace,
                                style = MaterialTheme.typography.bodySmall,
                            )
                        }
                    }
                }
            }

            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("Telemetry & Last Synthesis", style = MaterialTheme.typography.titleMedium)
                    Text("Thermal: ${state.telemetry.thermalState} | RAM PSS: ${state.telemetry.memoryPssMb} MB")
                    val m = state.lastMetrics
                    if (m != null) {
                        Text(
                            text = "TTFA: ${m.ttfaMs} ms | RTF: ${"%.3f".format(m.rtf)} | Audio: ${m.totalAudioMs} ms (${m.chunkCount} chunks)",
                            fontFamily = FontFamily.Monospace,
                            style = MaterialTheme.typography.bodySmall,
                        )
                    } else {
                        Text("No utterances synthesized yet.")
                    }
                }
            }

            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Appliance Operations", style = MaterialTheme.typography.titleMedium)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(
                            onClick = onRequestBatteryExemption,
                            enabled = !batteryOptIgnored,
                        ) {
                            Text(if (batteryOptIgnored) "Doze Exempted" else "Exempt Doze")
                        }
                        Button(onClick = onRunLocalSelfTest) {
                            Text("Local Audio Self-Test")
                        }
                    }
                    if (selfTestLog.isNotEmpty()) {
                        Text(
                            text = selfTestLog,
                            fontFamily = FontFamily.Monospace,
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }
                }
            }
            Spacer(modifier = Modifier.height(16.dp))
    }
}
