package com.wearai.localtts.server.ui

import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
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
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriModelVariant
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.service.ServerUiState

private enum class DashboardTab { DASHBOARD, AUDIO_LIST, TIMELINE }

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ServerDashboardScreen(
    state: ServerUiState,
    testerState: LoopbackTesterUiState,
    batteryOptIgnored: Boolean,
    onStartServer: (
        engineId: String,
        backend: EngineBackend,
        irodoriVariant: String,
        preferDistilledDecoder: Boolean,
        streamingDecode: Boolean,
        vcEnabled: Boolean,
        vcPreserveF0: Boolean,
    ) -> Unit,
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
    var activeTab by remember { mutableStateOf(DashboardTab.DASHBOARD) }
    var timelineTargetRunId by remember { mutableStateOf<Long?>(null) }
    var selectedEngine by remember(state.activeEngineId) { mutableStateOf(state.activeEngineId) }
    var selectedBackend by remember(state.activeBackend) { mutableStateOf(state.activeBackend) }
    var selectedIrodoriVariant by remember(state.irodoriVariantId) { mutableStateOf(state.irodoriVariantId) }
    var preferDistilledDecoder by remember(state.preferDistilledDecoder) { mutableStateOf(state.preferDistilledDecoder) }
    var streamingDecode by remember(state.streamingDecodeEnabled) { mutableStateOf(state.streamingDecodeEnabled) }
    var vcEnabled by remember(state.vcFilterEnabled) { mutableStateOf(state.vcFilterEnabled) }
    var vcPreserveF0 by remember(state.vcPreserveF0) { mutableStateOf(state.vcPreserveF0) }
    var wsUrlInput by remember(state.port) { mutableStateOf(LoopbackTtsTester.defaultLoopbackUrl(state.port)) }
    var testTextInput by remember { mutableStateOf(LoopbackTtsTester.PRESET_UTTERANCES[1].text) }
    var deliveryMode by remember(testerState.deliveryMode) { mutableStateOf(testerState.deliveryMode) }

    val configChanged = state.isRunning && (
        selectedEngine != state.activeEngineId ||
            selectedBackend != state.activeBackend ||
            selectedIrodoriVariant != state.irodoriVariantId ||
            preferDistilledDecoder != state.preferDistilledDecoder ||
            streamingDecode != state.streamingDecodeEnabled ||
            vcEnabled != state.vcFilterEnabled ||
            vcPreserveF0 != state.vcPreserveF0
        )
    val audioCount = testerState.history.size
    val timelineCount = testerState.history.count { it.timeline != null }

    Scaffold(
        topBar = {
            TabRow(selectedTabIndex = activeTab.ordinal) {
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
                            if (audioCount > 0) "音声リスト ($audioCount)" else "音声リスト",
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
        },
    ) { padding ->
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
                onOpenTimeline = { runId ->
                    timelineTargetRunId = runId
                    activeTab = DashboardTab.TIMELINE
                },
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

        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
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
                                selected = selectedEngine == id,
                                onClick = { selectedEngine = id },
                                label = { Text(id) },
                            )
                        }
                    }

                    Text("Compute Mode (S26 Ultra)", style = MaterialTheme.typography.labelLarge)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilterChip(
                            selected = selectedBackend == EngineBackend.QNN_HTP,
                            onClick = { selectedBackend = EngineBackend.QNN_HTP },
                            label = { Text("NPU Max (QNN HTP)") },
                        )
                        FilterChip(
                            selected = selectedBackend == EngineBackend.CPU,
                            onClick = { selectedBackend = EngineBackend.CPU },
                            label = { Text("CPU Only (INT8)") },
                        )
                    }

                    if (selectedEngine == IrodoriTtsOnnxEngine.ENGINE_ID) {
                        Text("Irodori Model Variant", style = MaterialTheme.typography.labelLarge)
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            IrodoriModelVariant.entries.forEach { variant ->
                                FilterChip(
                                    selected = selectedIrodoriVariant == variant.id,
                                    onClick = { selectedIrodoriVariant = variant.id },
                                    label = { Text(variant.displayName) },
                                )
                            }
                        }
                        Text("Irodori Decoder & Server Output", style = MaterialTheme.typography.labelLarge)
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            FilterChip(
                                selected = preferDistilledDecoder,
                                onClick = { preferDistilledDecoder = true },
                                label = { Text("Distilled 24k (DeNA)") },
                            )
                            FilterChip(
                                selected = !preferDistilledDecoder,
                                onClick = { preferDistilledDecoder = false },
                                label = { Text("Original 48k") },
                            )
                            FilterChip(
                                selected = streamingDecode,
                                onClick = { streamingDecode = !streamingDecode },
                                label = { Text(if (streamingDecode) "Stream Decode: ON" else "Stream Decode: OFF") },
                            )
                        }
                    }

                    if (selectedEngine == GoogleTtsSeedVcEngine.ENGINE_ID) {
                        Text("Google TTS + Seed-VC Filter", style = MaterialTheme.typography.labelLarge)
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            FilterChip(
                                selected = vcEnabled,
                                onClick = { vcEnabled = true },
                                label = { Text("Seed-VC ON") },
                            )
                            FilterChip(
                                selected = !vcEnabled,
                                onClick = { vcEnabled = false },
                                label = { Text("Passthrough (Raw TTS)") },
                            )
                        }
                        if (vcEnabled) {
                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalArrangement = Arrangement.spacedBy(4.dp),
                            ) {
                                FilterChip(
                                    selected = !vcPreserveF0,
                                    onClick = { vcPreserveF0 = false },
                                    label = { Text("Prosody Regen (F0 OFF)") },
                                )
                                FilterChip(
                                    selected = vcPreserveF0,
                                    onClick = { vcPreserveF0 = true },
                                    label = { Text("Keep F0 (F0 ON)") },
                                )
                            }
                        }
                    }

                    if (state.runtimeDiagnostics.isNotEmpty()) {
                        Text(
                            text = state.runtimeDiagnostics,
                            fontFamily = FontFamily.Monospace,
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            onClick = {
                                onStartServer(
                                    selectedEngine,
                                    selectedBackend,
                                    selectedIrodoriVariant,
                                    preferDistilledDecoder,
                                    streamingDecode,
                                    vcEnabled,
                                    vcPreserveF0,
                                )
                            },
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
                        onValueChange = { wsUrlInput = it },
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
                                onClick = { deliveryMode = mode },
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
                                onClick = { testTextInput = preset.text },
                                label = { Text(preset.label) },
                            )
                        }
                    }

                    OutlinedTextField(
                        value = testTextInput,
                        onValueChange = { testTextInput = it },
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
                                        onClick = {
                                            timelineTargetRunId = latest.runId
                                            activeTab = DashboardTab.TIMELINE
                                        },
                                    ) {
                                        Text("Timeline 検証 (${latest.timeline.rows.size} rows)")
                                    }
                                }
                            }
                        }
                    }

                    if (testerState.history.isNotEmpty()) {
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
                                TextButton(onClick = { activeTab = DashboardTab.AUDIO_LIST }) {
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
}
