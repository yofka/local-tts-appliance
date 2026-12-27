package com.wearai.localtts.server.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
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
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch
import kotlin.math.roundToInt
import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.server.client.LoopbackTesterUiState
import com.wearai.localtts.server.client.LoopbackTtsTester
import com.wearai.localtts.server.client.PlaybackDeliveryMode
import com.wearai.localtts.server.client.QualityRating
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.Qwen3TtsMnnEngine
import com.wearai.localtts.server.engine.RemoteIrodoriServerEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
import com.wearai.localtts.server.model.ModelManagerUiState
import com.wearai.localtts.server.service.ResourceFormatters
import com.wearai.localtts.server.service.ResourceMonitorUiState
import com.wearai.localtts.server.service.ServerPendingAction
import com.wearai.localtts.server.service.ServerUiState
import com.wearai.localtts.server.systemtts.SystemTtsRuntimeState
import com.wearai.localtts.server.voice.EngineVoiceOption
import com.wearai.localtts.server.voice.VoiceCatalogUiState

private enum class DashboardTab { DASHBOARD, AUDIO_LIST, TIMELINE, MODELS }

private enum class RightPaneTab { AUDIO_LIST, TIMELINE, MODELS }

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

internal const val DEFAULT_VISIBLE_STARTUP_LOG_LINES = 3

private val PLACEHOLDER_ENGINE_IDS = setOf("zonos3-mini-ggml", "cosyvoice3-mnn")

/**
 * Returns all implemented engines that should appear in the dashboard engine selector,
 * excluding unimplemented Phase 2+ placeholder stubs without hardcoding an arbitrary count.
 */
internal fun selectVisibleDashboardEngines(availableEngines: List<String>): List<String> =
    availableEngines.filterNot { it in PLACEHOLDER_ENGINE_IDS }

/**
 * Returns `true` when a server start or restart has just completed (transitioning into
 * running & idle after either observing [sawStarting] or transitioning from `!prevIsRunning`).
 */
internal fun shouldShowServerStartedSnackbar(
    sawStarting: Boolean,
    prevIsRunning: Boolean,
    nowIsStarting: Boolean,
    nowIsRunning: Boolean,
    nowPendingAction: ServerPendingAction,
): Boolean = !nowIsStarting &&
    nowPendingAction == ServerPendingAction.NONE &&
    nowIsRunning &&
    (sawStarting || !prevIsRunning)

/**
 * Returns at most the latest [maxLines] startup log entries for compact UI display,
 * falling back to line-split [fallbackDiagnostics] when no explicit startup log list exists.
 */
internal fun selectRecentStartupLogs(
    logs: List<String>,
    fallbackDiagnostics: String = "",
    maxLines: Int = DEFAULT_VISIBLE_STARTUP_LOG_LINES,
): List<String> {
    val limit = maxLines.coerceAtLeast(1)
    val cleaned = logs.map { it.trim() }.filter { it.isNotEmpty() }
    if (cleaned.isNotEmpty()) {
        return cleaned.takeLast(limit)
    }
    return fallbackDiagnostics
        .lineSequence()
        .map { it.trim() }
        .filter { it.isNotEmpty() }
        .toList()
        .takeLast(limit)
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ServerDashboardScreen(
    state: ServerUiState,
    testerState: LoopbackTesterUiState,
    resourceState: ResourceMonitorUiState = ResourceMonitorUiState(),
    modelManagerState: ModelManagerUiState = ModelManagerUiState(),
    voiceCatalogState: VoiceCatalogUiState = VoiceCatalogUiState(),
    systemTtsState: SystemTtsRuntimeState = SystemTtsRuntimeState(),
    initialDraftParams: EngineLaunchParams? = null,
    isPreferredTtsEngine: Boolean = false,
    preferredTtsEnginePackage: String = "",
    openedFromSystemTtsSettings: Boolean = false,
    initialTabRequest: String? = null,
    systemTtsTestLog: String = "",
    onConsumeInitialTabRequest: () -> Unit = {},
    onDismissSystemTtsSettingsBanner: () -> Unit = {},
    onOpenAndroidTtsSettings: () -> Unit = {},
    onApplySystemTtsConfig: (EngineLaunchParams) -> Unit = {},
    onResetSystemTtsAutoDetect: () -> Unit = {},
    onSelectIdleUnloadTimeout: (Long) -> Unit = {},
    onReleaseSystemTtsEngine: () -> Unit = {},
    onRunSystemTtsApiTest: () -> Unit = {},
    batteryOptIgnored: Boolean,
    onStartServer: (EngineLaunchParams) -> Unit,
    onStopServer: () -> Unit,
    onSelectVoice: (engineId: String, option: EngineVoiceOption) -> Unit = { _, _ -> },
    onUpdateIrodoriCustomCaption: (String) -> Unit = {},
    onSelectSeedVcRefVoice: (String) -> Unit = {},
    onDownloadAllJaPhononVoices: () -> Unit = {},
    onFetchFullPhononCatalog: () -> Unit = {},
    onImportReferenceWav: () -> Unit = {},
    onRefreshVoices: () -> Unit = {},
    onUpdateRoutingVoices: (enVoiceId: String?, esVoiceId: String?) -> Unit = { _, _ -> },
    onRunLoopbackTest: (wsUrl: String, text: String, language: String, deliveryMode: PlaybackDeliveryMode) -> Unit,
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
    onRefreshModels: () -> Unit = {},
    onStartModelDownload: (engineId: String, sourceUrl: String, hfToken: String?) -> Unit = { _, _, _ -> },
    onCancelModelDownload: (engineId: String) -> Unit = {},
    onDeleteModelFile: (engineId: String, relativePath: String) -> Unit = { _, _ -> },
    onDeleteAllModelFiles: (engineId: String) -> Unit = {},
    onCopyModelPath: (path: String) -> Unit = {},
    onUpdateHfToken: (token: String) -> Unit = {},
    onVerifyHfToken: (token: String?) -> Unit = {},
    onOpenExternalUrl: (url: String) -> Unit = {},
    modelCopyNotice: String = "",
    onRequestBatteryExemption: () -> Unit,
    onRunLocalSelfTest: () -> Unit,
    onCopyDiagnosticLogs: () -> Unit = {},
    onOpenManual: (anchor: String?) -> Unit = {},
    selfTestLog: String,
) {
    var layoutMode by remember { mutableStateOf(FoldableLayoutMode.AUTO) }
    var activeTab by remember { mutableStateOf(DashboardTab.DASHBOARD) }
    var rightPaneTab by remember { mutableStateOf(RightPaneTab.AUDIO_LIST) }
    var timelineTargetRunId by remember { mutableStateOf<Long?>(null) }
    val dashboardScrollState = rememberScrollState()
    val modelManagerScrollState = rememberScrollState()
    val snackbarHostState = remember { SnackbarHostState() }
    val focusManager = LocalFocusManager.current

    var draftParams by remember {
        mutableStateOf(
            if (state.isRunning || state.isStarting) {
                state.launchParams
            } else {
                initialDraftParams ?: state.launchParams
            },
        )
    }
    LaunchedEffect(initialDraftParams) {
        if (initialDraftParams != null && !state.isRunning && !state.isBusy) {
            draftParams = initialDraftParams
        }
    }
    LaunchedEffect(state.isRunning, state.launchParams) {
        if (state.isRunning && !state.isBusy && draftParams.withoutVoiceSelection() != state.launchParams.withoutVoiceSelection()) {
            draftParams = state.launchParams
        }
    }

    var initializedRunningCheck by remember { mutableStateOf(false) }
    var prevIsRunning by remember { mutableStateOf(state.isRunning) }
    var sawStarting by remember { mutableStateOf(state.isStarting) }
    LaunchedEffect(state.isStarting, state.isRunning, state.pendingAction) {
        if (!initializedRunningCheck) {
            initializedRunningCheck = true
            prevIsRunning = state.isRunning
            sawStarting = state.isStarting
            return@LaunchedEffect
        }
        if (state.isStarting) {
            sawStarting = true
        }
        val completedStart = shouldShowServerStartedSnackbar(
            sawStarting = sawStarting,
            prevIsRunning = prevIsRunning,
            nowIsStarting = state.isStarting,
            nowIsRunning = state.isRunning,
            nowPendingAction = state.pendingAction,
        )
        if (!state.isStarting) {
            sawStarting = false
        }
        prevIsRunning = state.isRunning
        if (completedStart) {
            snackbarHostState.currentSnackbarData?.dismiss()
            snackbarHostState.showSnackbar(
                message = "サーバー起動完了 (${engineDisplayName(state.activeEngineId)} :${state.port})",
                duration = SnackbarDuration.Short,
            )
        }
    }

    var wsUrlInput by remember(state.port) { mutableStateOf(LoopbackTtsTester.defaultLoopbackUrl(state.port)) }
    var testTextInput by remember { mutableStateOf(LoopbackTtsTester.PRESET_UTTERANCES[1].text) }
    var testLanguageInput by remember { mutableStateOf("auto") }
    var deliveryMode by remember(testerState.deliveryMode) { mutableStateOf(testerState.deliveryMode) }

    val configChanged = state.isRunning &&
        draftParams.withoutVoiceSelection() != state.launchParams.withoutVoiceSelection()
    val audioCount = testerState.history.size
    val timelineCount = testerState.history.count { it.timeline != null }

    BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
        val useTwoPane = shouldUseFoldableTwoPane(maxWidth.value, layoutMode)

        LaunchedEffect(initialTabRequest, useTwoPane) {
            if (initialTabRequest == MainActivity.TAB_MODELS) {
                if (useTwoPane) {
                    rightPaneTab = RightPaneTab.MODELS
                } else {
                    activeTab = DashboardTab.MODELS
                }
                onConsumeInitialTabRequest()
            }
        }

        // Intercept Android system back gesture/button so sub-screens return to the main screen
        // instead of sending the app to the background.
        BackHandler(enabled = !useTwoPane && activeTab != DashboardTab.DASHBOARD) {
            activeTab = DashboardTab.DASHBOARD
        }
        BackHandler(enabled = useTwoPane && rightPaneTab != RightPaneTab.AUDIO_LIST) {
            rightPaneTab = RightPaneTab.AUDIO_LIST
        }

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
        val openModelManager: () -> Unit = {
            if (useTwoPane) {
                rightPaneTab = RightPaneTab.MODELS
            } else {
                activeTab = DashboardTab.MODELS
            }
        }
        val cycleLayoutMode: () -> Unit = {
            val all = FoldableLayoutMode.entries
            layoutMode = all[(all.indexOf(layoutMode) + 1) % all.size]
        }

        Scaffold(
            contentWindowInsets = WindowInsets.safeDrawing,
            snackbarHost = { SnackbarHost(hostState = snackbarHostState) },
            topBar = {
                Column(modifier = Modifier.fillMaxWidth()) {
                    if (useTwoPane) {
                        Surface(
                            tonalElevation = 2.dp,
                            modifier = Modifier
                                .fillMaxWidth()
                                .statusBarsPadding(),
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 16.dp, vertical = 6.dp),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    text = "ローカルTTS（折りたたみ2画面）",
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
                                    OutlinedButton(onClick = { onOpenManual(null) }) {
                                        Text("? マニュアル")
                                    }
                                    FilterChip(
                                        selected = layoutMode != FoldableLayoutMode.AUTO,
                                        onClick = cycleLayoutMode,
                                        label = { Text("表示: ${layoutMode.label}") },
                                    )
                                }
                            }
                        }
                    } else {
                        Surface(
                            tonalElevation = 2.dp,
                            modifier = Modifier
                                .fillMaxWidth()
                                .statusBarsPadding(),
                        ) {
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
                                        text = { Text("生成") },
                                    )
                                    Tab(
                                        selected = activeTab == DashboardTab.AUDIO_LIST,
                                        onClick = { activeTab = DashboardTab.AUDIO_LIST },
                                        text = {
                                            Text(
                                                if (audioCount > 0) "音声($audioCount)" else "音声",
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
                                                if (timelineCount > 0) "計測($timelineCount)" else "計測",
                                            )
                                        },
                                    )
                                    Tab(
                                        selected = activeTab == DashboardTab.MODELS,
                                        onClick = { activeTab = DashboardTab.MODELS },
                                        text = { Text("モデル") },
                                    )
                                }
                                TextButton(onClick = { onOpenManual(null) }) {
                                    Text("?")
                                }
                                TextButton(onClick = cycleLayoutMode) {
                                    Text(layoutMode.label)
                                }
                            }
                        }
                    }
                    LiveResourceMonitorBar(
                        resourceState = resourceState,
                        onOpenProfiler = { openTimelineForRun(null) },
                    )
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
                        resourceState = resourceState,
                        scrollState = dashboardScrollState,
                        voiceCatalogState = voiceCatalogState,
                        systemTtsState = systemTtsState,
                        isPreferredTtsEngine = isPreferredTtsEngine,
                        preferredTtsEnginePackage = preferredTtsEnginePackage,
                        openedFromSystemTtsSettings = openedFromSystemTtsSettings,
                        systemTtsTestLog = systemTtsTestLog,
                        onOpenAndroidTtsSettings = onOpenAndroidTtsSettings,
                        onApplySystemTtsConfig = onApplySystemTtsConfig,
                        onResetSystemTtsAutoDetect = onResetSystemTtsAutoDetect,
                        onSelectIdleUnloadTimeout = onSelectIdleUnloadTimeout,
                        onReleaseSystemTtsEngine = onReleaseSystemTtsEngine,
                        onRunSystemTtsApiTest = onRunSystemTtsApiTest,
                        onDismissSystemTtsSettingsBanner = onDismissSystemTtsSettingsBanner,
                        batteryOptIgnored = batteryOptIgnored,
                        draftParams = draftParams,
                        onDraftParamsChange = { draftParams = it },
                        configChanged = configChanged,
                        wsUrlInput = wsUrlInput,
                        onWsUrlChange = { wsUrlInput = it },
                        testTextInput = testTextInput,
                        onTestTextChange = { testTextInput = it },
                        testLanguageInput = testLanguageInput,
                        onTestLanguageChange = { testLanguageInput = it },
                        deliveryMode = deliveryMode,
                        onDeliveryModeChange = { deliveryMode = it },
                        onStartServer = { params ->
                            focusManager.clearFocus()
                            onStartServer(params)
                        },
                        onStopServer = {
                            focusManager.clearFocus()
                            onStopServer()
                        },
                        onSelectVoice = onSelectVoice,
                        onUpdateIrodoriCustomCaption = onUpdateIrodoriCustomCaption,
                        onSelectSeedVcRefVoice = onSelectSeedVcRefVoice,
                        onDownloadAllJaPhononVoices = onDownloadAllJaPhononVoices,
                        onFetchFullPhononCatalog = onFetchFullPhononCatalog,
                        onImportReferenceWav = onImportReferenceWav,
                        onRefreshVoices = onRefreshVoices,
                        onUpdateRoutingVoices = onUpdateRoutingVoices,
                        onRunLoopbackTest = onRunLoopbackTest,
                        onCancelLoopbackTest = onCancelLoopbackTest,
                        onClearLoopbackHistory = onClearLoopbackHistory,
                        onReplayRun = onReplayRun,
                        onStopReplay = onStopReplay,
                        onOpenAudioList = openAudioList,
                        onOpenTimeline = openTimelineForRun,
                        onOpenModelManager = openModelManager,
                        onRequestBatteryExemption = onRequestBatteryExemption,
                        onRunLocalSelfTest = onRunLocalSelfTest,
                        onCopyDiagnosticLogs = onCopyDiagnosticLogs,
                        onOpenManual = onOpenManual,
                        selfTestLog = selfTestLog,
                        showCompactHistory = false,
                        installedModelFiles = modelManagerState.models
                            .firstOrNull { it.engineId == draftParams.engineId }
                            ?.files
                            ?.map { it.relativePath }
                            .orEmpty(),
                        modifier = Modifier
                            .weight(0.50f)
                            .fillMaxHeight(),
                    )

                    VerticalDivider(thickness = 1.dp)

                    // Right Pane: Generated Audio List (default) / Timeline / Model Manager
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
                                        if (audioCount > 0) "音声リスト ($audioCount)" else "音声リスト",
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
                                        if (timelineCount > 0) "計測 ($timelineCount)" else "計測",
                                    )
                                },
                            )
                            Tab(
                                selected = rightPaneTab == RightPaneTab.MODELS,
                                onClick = { rightPaneTab = RightPaneTab.MODELS },
                                text = { Text("モデル管理") },
                            )
                        }
                        when (rightPaneTab) {
                            RightPaneTab.AUDIO_LIST -> AudioHistoryScreen(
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
                            RightPaneTab.TIMELINE -> TimelineProfilerScreen(
                                testerState = testerState,
                                resourceState = resourceState,
                                onJumpToDashboard = { rightPaneTab = RightPaneTab.AUDIO_LIST },
                                initialSelectedRunId = timelineTargetRunId,
                                modifier = Modifier.fillMaxSize(),
                            )
                            RightPaneTab.MODELS -> ModelManagerScreen(
                                state = modelManagerState,
                                onRefresh = onRefreshModels,
                                onStartDownload = onStartModelDownload,
                                onCancelDownload = onCancelModelDownload,
                                onDeleteFile = onDeleteModelFile,
                                onDeleteAllFiles = onDeleteAllModelFiles,
                                onCopyPath = onCopyModelPath,
                                onUpdateHfToken = onUpdateHfToken,
                                onVerifyHfToken = onVerifyHfToken,
                                onOpenUrl = onOpenExternalUrl,
                                pathCopyNotice = modelCopyNotice,
                                scrollState = modelManagerScrollState,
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
                    resourceState = resourceState,
                    onJumpToDashboard = { activeTab = DashboardTab.DASHBOARD },
                    initialSelectedRunId = timelineTargetRunId,
                    modifier = Modifier.padding(padding),
                )
                return@Scaffold
            }

            if (activeTab == DashboardTab.MODELS) {
                ModelManagerScreen(
                    state = modelManagerState,
                    onRefresh = onRefreshModels,
                    onStartDownload = onStartModelDownload,
                    onCancelDownload = onCancelModelDownload,
                    onDeleteFile = onDeleteModelFile,
                    onDeleteAllFiles = onDeleteAllModelFiles,
                    onCopyPath = onCopyModelPath,
                    onUpdateHfToken = onUpdateHfToken,
                    onVerifyHfToken = onVerifyHfToken,
                    onOpenUrl = onOpenExternalUrl,
                    pathCopyNotice = modelCopyNotice,
                    scrollState = modelManagerScrollState,
                    modifier = Modifier.padding(padding),
                )
                return@Scaffold
            }

            DashboardGeneratorPane(
                state = state,
                testerState = testerState,
                resourceState = resourceState,
                scrollState = dashboardScrollState,
                voiceCatalogState = voiceCatalogState,
                systemTtsState = systemTtsState,
                isPreferredTtsEngine = isPreferredTtsEngine,
                preferredTtsEnginePackage = preferredTtsEnginePackage,
                openedFromSystemTtsSettings = openedFromSystemTtsSettings,
                systemTtsTestLog = systemTtsTestLog,
                onOpenAndroidTtsSettings = onOpenAndroidTtsSettings,
                onApplySystemTtsConfig = onApplySystemTtsConfig,
                onResetSystemTtsAutoDetect = onResetSystemTtsAutoDetect,
                onSelectIdleUnloadTimeout = onSelectIdleUnloadTimeout,
                onReleaseSystemTtsEngine = onReleaseSystemTtsEngine,
                onRunSystemTtsApiTest = onRunSystemTtsApiTest,
                onDismissSystemTtsSettingsBanner = onDismissSystemTtsSettingsBanner,
                batteryOptIgnored = batteryOptIgnored,
                draftParams = draftParams,
                onDraftParamsChange = { draftParams = it },
                configChanged = configChanged,
                wsUrlInput = wsUrlInput,
                onWsUrlChange = { wsUrlInput = it },
                testTextInput = testTextInput,
                onTestTextChange = { testTextInput = it },
                testLanguageInput = testLanguageInput,
                onTestLanguageChange = { testLanguageInput = it },
                deliveryMode = deliveryMode,
                onDeliveryModeChange = { deliveryMode = it },
                onStartServer = { params ->
                    focusManager.clearFocus()
                    onStartServer(params)
                },
                onStopServer = {
                    focusManager.clearFocus()
                    onStopServer()
                },
                onSelectVoice = onSelectVoice,
                onUpdateIrodoriCustomCaption = onUpdateIrodoriCustomCaption,
                onSelectSeedVcRefVoice = onSelectSeedVcRefVoice,
                onDownloadAllJaPhononVoices = onDownloadAllJaPhononVoices,
                onFetchFullPhononCatalog = onFetchFullPhononCatalog,
                onImportReferenceWav = onImportReferenceWav,
                onRefreshVoices = onRefreshVoices,
                onUpdateRoutingVoices = onUpdateRoutingVoices,
                onRunLoopbackTest = onRunLoopbackTest,
                onCancelLoopbackTest = onCancelLoopbackTest,
                onClearLoopbackHistory = onClearLoopbackHistory,
                onReplayRun = onReplayRun,
                onStopReplay = onStopReplay,
                onOpenAudioList = openAudioList,
                onOpenTimeline = openTimelineForRun,
                onOpenModelManager = openModelManager,
                onRequestBatteryExemption = onRequestBatteryExemption,
                onRunLocalSelfTest = onRunLocalSelfTest,
                onCopyDiagnosticLogs = onCopyDiagnosticLogs,
                onOpenManual = onOpenManual,
                selfTestLog = selfTestLog,
                showCompactHistory = true,
                installedModelFiles = modelManagerState.models
                    .firstOrNull { it.engineId == draftParams.engineId }
                    ?.files
                    ?.map { it.relativePath }
                    .orEmpty(),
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
    resourceState: ResourceMonitorUiState,
    scrollState: ScrollState,
    voiceCatalogState: VoiceCatalogUiState,
    systemTtsState: SystemTtsRuntimeState,
    isPreferredTtsEngine: Boolean,
    preferredTtsEnginePackage: String,
    openedFromSystemTtsSettings: Boolean,
    systemTtsTestLog: String,
    onOpenAndroidTtsSettings: () -> Unit,
    onApplySystemTtsConfig: (EngineLaunchParams) -> Unit,
    onResetSystemTtsAutoDetect: () -> Unit,
    onSelectIdleUnloadTimeout: (Long) -> Unit,
    onReleaseSystemTtsEngine: () -> Unit,
    onRunSystemTtsApiTest: () -> Unit,
    onDismissSystemTtsSettingsBanner: () -> Unit,
    batteryOptIgnored: Boolean,
    draftParams: EngineLaunchParams,
    onDraftParamsChange: (EngineLaunchParams) -> Unit,
    configChanged: Boolean,
    wsUrlInput: String,
    onWsUrlChange: (String) -> Unit,
    testTextInput: String,
    onTestTextChange: (String) -> Unit,
    testLanguageInput: String,
    onTestLanguageChange: (String) -> Unit,
    deliveryMode: PlaybackDeliveryMode,
    onDeliveryModeChange: (PlaybackDeliveryMode) -> Unit,
    onStartServer: (EngineLaunchParams) -> Unit,
    onStopServer: () -> Unit,
    onSelectVoice: (engineId: String, option: EngineVoiceOption) -> Unit,
    onUpdateIrodoriCustomCaption: (String) -> Unit,
    onSelectSeedVcRefVoice: (String) -> Unit,
    onDownloadAllJaPhononVoices: () -> Unit,
    onFetchFullPhononCatalog: () -> Unit,
    onImportReferenceWav: () -> Unit,
    onRefreshVoices: () -> Unit,
    onUpdateRoutingVoices: (enVoiceId: String?, esVoiceId: String?) -> Unit,
    onRunLoopbackTest: (wsUrl: String, text: String, language: String, deliveryMode: PlaybackDeliveryMode) -> Unit,
    onCancelLoopbackTest: () -> Unit,
    onClearLoopbackHistory: (keepFavorites: Boolean) -> Unit,
    onReplayRun: (runId: Long) -> Unit,
    onStopReplay: () -> Unit,
    onOpenAudioList: () -> Unit,
    onOpenTimeline: (runId: Long?) -> Unit,
    onOpenModelManager: () -> Unit,
    onRequestBatteryExemption: () -> Unit,
    onRunLocalSelfTest: () -> Unit,
    onCopyDiagnosticLogs: () -> Unit,
    onOpenManual: (anchor: String?) -> Unit,
    selfTestLog: String,
    showCompactHistory: Boolean,
    installedModelFiles: List<String> = emptyList(),
    modifier: Modifier = Modifier,
) {
    val coroutineScope = rememberCoroutineScope()
    val density = LocalDensity.current
    val sectionOffsets = remember { mutableStateMapOf<DashboardSectionId, Int>() }
    var viewportTopY by remember { mutableFloatStateOf(0f) }
    var showTocSheet by remember { mutableStateOf(false) }

    val thresholdPx = with(density) { 48.dp.roundToPx() }
    val floatingPillTriggerPx = with(density) { 96.dp.roundToPx() }
    val activeSection by remember {
        derivedStateOf {
            resolveActiveDashboardSection(
                scrollY = scrollState.value,
                sectionOffsets = sectionOffsets,
                thresholdPx = thresholdPx,
            )
        }
    }
    val showFloatingToc by remember {
        derivedStateOf { scrollState.value > floatingPillTriggerPx }
    }

    fun Modifier.registerSection(sectionId: DashboardSectionId): Modifier =
        this.onGloballyPositioned { coords ->
            val unscrolledY = (coords.positionInRoot().y - viewportTopY + scrollState.value)
                .roundToInt()
                .coerceAtLeast(0)
            sectionOffsets[sectionId] = unscrolledY
        }

    Box(
        modifier = modifier.onGloballyPositioned { coords ->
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
                text = "ローカルTTSサーバー",
                style = MaterialTheme.typography.headlineSmall,
                modifier = Modifier.weight(1f),
            )
            OutlinedButton(onClick = { showTocSheet = true }) {
                Text("☰ 目次")
            }
        }
        Text(
            text = "状態: ${state.statusMessage} | 接続クライアント: ${state.connectionCount}",
            style = MaterialTheme.typography.bodyMedium,
        )
        if (state.statusMessage.startsWith("エラー")) {
            Card(
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.errorContainer,
                ),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier.padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(
                        text = state.statusMessage,
                        color = MaterialTheme.colorScheme.onErrorContainer,
                        style = MaterialTheme.typography.bodySmall,
                    )
                    OutlinedButton(onClick = onOpenModelManager) {
                        Text("モデル管理・ダウンロードを開く")
                    }
                }
            }
        }

        Box(modifier = Modifier.fillMaxWidth().registerSection(DashboardSectionId.SYSTEM_TTS)) {
        SystemTtsStatusCard(
            systemTtsState = systemTtsState,
            draftParams = draftParams,
            isPreferredEngine = isPreferredTtsEngine,
            preferredEnginePackage = preferredTtsEnginePackage,
            openedFromSystemTtsSettings = openedFromSystemTtsSettings,
            systemTtsTestLog = systemTtsTestLog,
            onOpenAndroidTtsSettings = onOpenAndroidTtsSettings,
            onApplyCurrentConfig = onApplySystemTtsConfig,
            onResetAutoDetect = onResetSystemTtsAutoDetect,
            onSelectIdleUnloadTimeout = onSelectIdleUnloadTimeout,
            onReleaseOnDemandEngine = onReleaseSystemTtsEngine,
            onRunSystemTtsApiTest = onRunSystemTtsApiTest,
            onOpenModelManager = onOpenModelManager,
            onDismissSettingsBanner = onDismissSystemTtsSettingsBanner,
        )
        }

        Card(modifier = Modifier.fillMaxWidth().registerSection(DashboardSectionId.ENGINE_SWITCH)) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("TTSエンジン・モデル切替", style = MaterialTheme.typography.titleMedium)
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    selectVisibleDashboardEngines(state.availableEngines).forEach { id ->
                        FilterChip(
                            selected = draftParams.engineId == id,
                            onClick = {
                                val baseNext = if (
                                    draftParams.engineId != id &&
                                    (id == IrodoriTtsOnnxEngine.ENGINE_ID ||
                                        id == IrodoriCpuNativeEngine.ENGINE_ID ||
                                        id == RemoteIrodoriServerEngine.ENGINE_ID ||
                                        id == NeuTtsMiniEngine.ENGINE_ID ||
                                        id == PokkaTtsEngine.ENGINE_ID ||
                                        id == Lfm3AudioGgufEngine.ENGINE_ID ||
                                        id == ChibiTtsEngine.ENGINE_ID ||
                                        id == SerifuTtsEngine.ENGINE_ID ||
                                        id == Qwen3TtsMnnEngine.ENGINE_ID ||
                                        id == Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID)
                                ) {
                                    EngineLaunchParams.recommendedForEngine(id)
                                } else {
                                    draftParams.copy(engineId = id)
                                }
                                // Preserve multilingual routing settings across primary (JA) engine switches
                                val next = baseNext.copy(
                                    multilingualRoutingEnabled = draftParams.multilingualRoutingEnabled,
                                    nonJaEngineId = draftParams.nonJaEngineId,
                                    nonJaBackend = draftParams.nonJaBackend,
                                    routingLoadPolicy = draftParams.routingLoadPolicy,
                                    languageDetectionMode = draftParams.languageDetectionMode,
                                    routingEnVoiceId = draftParams.routingEnVoiceId,
                                    routingEsVoiceId = draftParams.routingEsVoiceId,
                                )
                                onDraftParamsChange(next)
                            },
                            label = { Text(engineDisplayName(id)) },
                        )
                    }
                }

                VoiceSelectionSection(
                    params = draftParams,
                    voiceState = voiceCatalogState,
                    onSelectVoice = onSelectVoice,
                    onUpdateIrodoriCustomCaption = onUpdateIrodoriCustomCaption,
                    onSelectSeedVcRefVoice = onSelectSeedVcRefVoice,
                    onDownloadAllJaPhononVoices = onDownloadAllJaPhononVoices,
                    onFetchFullPhononCatalog = onFetchFullPhononCatalog,
                    onImportReferenceWav = onImportReferenceWav,
                    onRefreshVoices = onRefreshVoices,
                )

                var showBackendInfoDialog by remember { mutableStateOf(false) }
                val backendGuide = remember(draftParams.engineId) {
                    engineBackendGuide(draftParams.engineId)
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Text(
                        text = "演算バックエンド (S26 Ultra)",
                        style = MaterialTheme.typography.labelLarge,
                    )
                    IconButton(
                        onClick = { showBackendInfoDialog = true },
                        modifier = Modifier.size(28.dp),
                    ) {
                        Surface(
                            shape = CircleShape,
                            color = MaterialTheme.colorScheme.secondaryContainer,
                            border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary),
                            modifier = Modifier.size(20.dp),
                        ) {
                            Box(contentAlignment = Alignment.Center) {
                                Text(
                                    text = "i",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontWeight = FontWeight.Bold,
                                    color = MaterialTheme.colorScheme.primary,
                                )
                            }
                        }
                    }
                    Text(
                        text = "推奨: ${backendGuide.recommendedLabel}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }
                if (showBackendInfoDialog) {
                    AlertDialog(
                        onDismissRequest = { showBackendInfoDialog = false },
                        title = { Text(backendGuide.title) },
                        text = {
                            Column(
                                modifier = Modifier.verticalScroll(rememberScrollState()),
                                verticalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Text(
                                    text = "推奨設定: ${backendGuide.recommendedLabel}",
                                    style = MaterialTheme.typography.labelLarge,
                                    fontWeight = FontWeight.Bold,
                                    color = MaterialTheme.colorScheme.primary,
                                )
                                Text(
                                    text = backendGuide.body,
                                    style = MaterialTheme.typography.bodySmall,
                                )
                            }
                        },
                        confirmButton = {
                            TextButton(onClick = { showBackendInfoDialog = false }) {
                                Text("閉じる")
                            }
                        },
                    )
                }
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    FilterChip(
                        selected = draftParams.backend == EngineBackend.QNN_HTP,
                        onClick = { onDraftParamsChange(draftParams.copy(backend = EngineBackend.QNN_HTP)) },
                        label = { Text("NPU優先 (QNN HTP)") },
                    )
                    FilterChip(
                        selected = draftParams.backend == EngineBackend.OPENCL,
                        onClick = { onDraftParamsChange(draftParams.copy(backend = EngineBackend.OPENCL)) },
                        label = {
                            Text(
                                if (draftParams.engineId == Lfm3AudioGgufEngine.ENGINE_ID) {
                                    "GPU (Adreno OpenCL)"
                                } else {
                                    "GPU (QNN GPU)"
                                },
                            )
                        },
                    )
                    FilterChip(
                        selected = draftParams.backend == EngineBackend.CPU,
                        onClick = { onDraftParamsChange(draftParams.copy(backend = EngineBackend.CPU)) },
                        label = { Text("CPUのみ (INT8)") },
                    )
                }

                ModelParameterPanel(
                    params = draftParams,
                    onChange = onDraftParamsChange,
                    installedModelFiles = installedModelFiles,
                )

                MultilingualRoutingSection(
                    params = draftParams,
                    voiceState = voiceCatalogState,
                    primaryEngineDisplayName = engineDisplayName(draftParams.engineId),
                    engineLabelProvider = ::engineDisplayName,
                    onParamsChange = onDraftParamsChange,
                    onLiveRoutingVoicesChanged = onUpdateRoutingVoices,
                    onOpenManual = onOpenManual,
                    modifier = Modifier.registerSection(DashboardSectionId.MULTILINGUAL_ROUTING),
                )

                val recentStartupLogs = remember(state.startupLogs, state.runtimeDiagnostics) {
                    selectRecentStartupLogs(
                        logs = state.startupLogs,
                        fallbackDiagnostics = state.runtimeDiagnostics,
                        maxLines = DEFAULT_VISIBLE_STARTUP_LOG_LINES,
                    )
                }
                var startupLogsExpanded by remember { mutableStateOf(false) }

                if (recentStartupLogs.isNotEmpty()) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "サーバー起動ログ（最新${DEFAULT_VISIBLE_STARTUP_LOG_LINES}行）",
                            style = MaterialTheme.typography.labelLarge,
                        )
                        TextButton(onClick = { startupLogsExpanded = !startupLogsExpanded }) {
                            Text(if (startupLogsExpanded) "折りたたむ" else "表示 (${recentStartupLogs.size}行)")
                        }
                    }
                    if (startupLogsExpanded) {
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
                                recentStartupLogs.forEach { line ->
                                    Text(
                                        text = line,
                                        fontFamily = FontFamily.Monospace,
                                        style = MaterialTheme.typography.bodySmall,
                                    )
                                }
                            }
                        }
                    }
                }

                if (state.isBusy) {
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                }

                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Button(
                        onClick = { onStartServer(draftParams) },
                        enabled = !state.isBusy && (!state.isRunning || configChanged),
                    ) {
                        if (state.isStarting) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(16.dp),
                                strokeWidth = 2.dp,
                            )
                            Spacer(modifier = Modifier.width(8.dp))
                            Text(if (state.isRunning || configChanged) "再起動中..." else "起動中...")
                        } else {
                            Text(if (configChanged) "設定を反映して再起動" else "サーバー起動")
                        }
                    }
                    OutlinedButton(
                        onClick = onStopServer,
                        enabled = !state.isBusy && state.isRunning,
                    ) {
                        if (state.isStopping) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(16.dp),
                                strokeWidth = 2.dp,
                            )
                            Spacer(modifier = Modifier.width(8.dp))
                            Text("停止中...")
                        } else {
                            Text("停止")
                        }
                    }
                }
            }
        }

        Card(modifier = Modifier.fillMaxWidth().registerSection(DashboardSectionId.LOOPBACK_TEST)) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("アプリ内 TTS生成・再生テスト", style = MaterialTheme.typography.titleMedium)
                Text(
                    text = "状態: ${testerState.statusMessage}",
                    style = MaterialTheme.typography.bodySmall,
                )

                OutlinedTextField(
                    value = wsUrlInput,
                    onValueChange = onWsUrlChange,
                    label = { Text("接続先 WebSocket URL") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )

                Text("再生モード", style = MaterialTheme.typography.labelLarge)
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

                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Text("言語指定 (リクエスト language)", style = MaterialTheme.typography.labelLarge)
                    ManualHelpDotButton(onClick = { onOpenManual(ManualLauncher.ANCHOR_DETECT) })
                }
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    listOf(
                        "auto" to "自動判別 (auto)",
                        "ja" to "日本語 (ja)",
                        "en" to "英語 (en)",
                        "es" to "スペイン語 (es)",
                    ).forEach { (code, label) ->
                        FilterChip(
                            selected = testLanguageInput == code,
                            onClick = { onTestLanguageChange(code) },
                            label = { Text(label) },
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
                    label = { Text("読み上げ原稿") },
                    minLines = 2,
                    maxLines = 4,
                    modifier = Modifier.fillMaxWidth(),
                )

                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        onClick = { onRunLoopbackTest(wsUrlInput, testTextInput, testLanguageInput, deliveryMode) },
                        enabled = !testerState.isBusy && wsUrlInput.isNotBlank() && testTextInput.isNotBlank(),
                    ) { Text(if (testerState.isBusy) "生成中..." else "生成して再生") }
                    OutlinedButton(
                        onClick = onCancelLoopbackTest,
                        enabled = testerState.isBusy,
                    ) { Text("停止 / キャンセル") }
                }

                val latest = testerState.latestRun
                if (latest != null) {
                    HorizontalDivider()
                    Text(
                        text = "最新の結果 [${latest.engineLabel} / ${latest.deliveryMode.shortLabel}]",
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.Bold,
                    )
                    if (latest.error != null) {
                        Text(
                            text = "エラー: ${latest.error}",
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
                        latest.resourceProfile?.summary?.let { rs ->
                            Text(
                                text = buildString {
                                    append("生成負荷 [${rs.effectiveBackendBadge.ifBlank { "-" }}]: ")
                                    append("CPU最大 ${rs.peakCpuPercent.toInt()}%")
                                    append(" | RAM最大 ${ResourceFormatters.formatMemoryMb(rs.peakPssMb)} (${ResourceFormatters.formatDeltaMb(rs.deltaPssMb)})")
                                    rs.peakTempC?.let { append(" | ${ResourceFormatters.formatTempC(it)}") }
                                    rs.peakPowerWatts?.let { append(" | ${ResourceFormatters.formatPowerW(it)}") }
                                },
                                fontFamily = FontFamily.Monospace,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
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
                                    Text("タイムライン検証 (${latest.timeline.rows.size}行)")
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
                            text = "最近の履歴 (${testerState.history.size}/${LoopbackTtsTester.MAX_HISTORY_SIZE})",
                            style = MaterialTheme.typography.labelLarge,
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            TextButton(onClick = onOpenAudioList) {
                                Text("音声リストを開く")
                            }
                            TextButton(onClick = { onClearLoopbackHistory(true) }) {
                                Text("履歴クリア")
                            }
                        }
                    }
                    testerState.history.forEach { rec ->
                        val preview = if (rec.text.length > 18) rec.text.take(18) + "…" else rec.text
                        val tag = "${rec.engineLabel}/${rec.deliveryMode.shortLabel}"
                        val summary = if (rec.error != null) {
                            "#${rec.runId} [$tag] エラー: ${rec.error}"
                        } else if (rec.cancelled) {
                            "#${rec.runId} [$tag] キャンセル (${rec.generationCompleteMs}ms) — $preview"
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

        Card(modifier = Modifier.fillMaxWidth().registerSection(DashboardSectionId.NETWORK_ENDPOINTS)) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("USB / Wi-Fi 接続先一覧", style = MaterialTheme.typography.titleMedium)
                if (state.telemetry.localAddresses.isEmpty()) {
                    Text("有効な USB / Wi-Fi IPv4 アドレスが検出されません。")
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

        Card(modifier = Modifier.fillMaxWidth().registerSection(DashboardSectionId.DEVICE_STATUS)) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("端末状態・直近の合成結果", style = MaterialTheme.typography.titleMedium)
                val live = if (resourceState.isVisible) resourceState.current else state.telemetry.resourceSample
                if (live != null && live.timestampMs > 0L) {
                    val deltaTag = resourceState.modelLoadDeltaMb?.let { " (${ResourceFormatters.formatDeltaMb(it)})" }.orEmpty()
                    Text(
                        text = "CPU: ${live.appCpuPercent.toInt()}% (${"%.1f".format(live.activeCores)}/${live.cpuCoreCount}c, ${live.threadCount}T) | RAM: ${ResourceFormatters.formatMemoryMb(live.memoryPssMb)}$deltaTag",
                        fontFamily = FontFamily.Monospace,
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Text(
                        text = "発熱: ${live.thermalState} (${ResourceFormatters.formatTempC(live.batteryTempC)} / HR ${ResourceFormatters.formatHeadroom(live.thermalHeadroom)}) | 電力: ${ResourceFormatters.formatPowerW(live.powerWatts, live.isCharging)}",
                        fontFamily = FontFamily.Monospace,
                        style = MaterialTheme.typography.bodySmall,
                    )
                    if (resourceState.isVisible) {
                        Text(
                            text = "実効バックエンド: ${resourceState.effectiveBackend.displayLabel}${resourceState.effectiveBackend.fallbackNote?.let { " ($it)" }.orEmpty()}",
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }
                } else {
                    Text("発熱状態: ${state.telemetry.thermalState} | メモリ使用量: ${state.telemetry.memoryPssMb} MB")
                }
                val m = state.lastMetrics
                if (m != null) {
                    Text(
                        text = "初回遅延: ${m.ttfaMs} ms | RTF: ${"%.3f".format(m.rtf)} | 音声長: ${m.totalAudioMs} ms (${m.chunkCount} チャンク)",
                        fontFamily = FontFamily.Monospace,
                        style = MaterialTheme.typography.bodySmall,
                    )
                } else {
                    Text("まだ音声合成は実行されていません。")
                }
            }
        }

        Card(modifier = Modifier.fillMaxWidth().registerSection(DashboardSectionId.SELF_TEST)) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("端末設定・セルフテスト", style = MaterialTheme.typography.titleMedium)
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    OutlinedButton(
                        onClick = onRequestBatteryExemption,
                        enabled = !batteryOptIgnored,
                    ) {
                        Text(if (batteryOptIgnored) "省電力対象外済み" else "省電力対象外にする")
                    }
                    Button(onClick = onRunLocalSelfTest) {
                        Text("ローカル音声セルフテスト")
                    }
                    OutlinedButton(onClick = onCopyDiagnosticLogs) {
                        Text("診断ログをコピー (logcat)")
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
        Spacer(modifier = Modifier.height(64.dp))
    }

    if (showFloatingToc) {
        FloatingDashboardTocPill(
            activeSection = activeSection,
            onClick = { showTocSheet = true },
            modifier = Modifier
                .align(Alignment.BottomEnd)
                .padding(end = 16.dp, bottom = 16.dp),
        )
    }

    if (showTocSheet) {
        DashboardTocBottomSheet(
            activeSection = activeSection,
            onSelectSection = { targetSection ->
                showTocSheet = false
                val targetY = sectionOffsets[targetSection] ?: 0
                coroutineScope.launch {
                    scrollState.animateScrollTo(targetY.coerceAtLeast(0))
                }
            },
            onOpenManual = { onOpenManual(ManualLauncher.ANCHOR_CONCEPT) },
            onDismiss = { showTocSheet = false },
        )
    }
    }
}

internal data class BackendGuideInfo(
    val title: String,
    val recommendedLabel: String,
    val body: String,
)

internal fun engineBackendGuide(engineId: String): BackendGuideInfo = when (engineId) {
    NeuTtsMiniEngine.ENGINE_ID -> BackendGuideInfo(
        title = "NeuTTS Mini 1 の演算バックエンド",
        recommendedLabel = "CPUのみ（Android専用最適化）",
        body = buildString {
            appendLine("【対応状況】")
            appendLine("• CPU: 対応（公式最適）— ggml + ARM64 独自 Q8_0 カーネル（fp16 / dotprod / 実行時 i8mm SMMLA）")
            appendLine("• NPU: 非対応（NPU/Core ML は Apple Neural Engine のみ。Qualcomm QNN HTP は未実装）")
            appendLine("• GPU: 非対応（OpenCL / Vulkan 未実装）")
            appendLine()
            appendLine("※この画面で NPU や GPU を選んでも、NeuTTS Mini 1 の内部推論は常に ARM64 CPU で動作します。")
            appendLine()
            appendLine("【なぜ CPU が最速か】")
            appendLine("37M パラメータ（約52MB）の超小型・逐次自己回帰モデルのため、NPU/GPU への転送やディスパッチ負荷より CPU のキャッシュ上で i8mm 行列命令を直接回す方が低遅延になります（公式 Android 中央値 TTFA 48 ms / RTF 0.095）。")
            appendLine()
            appendLine("【スレッド設定のおすすめ】")
            append("まず「スレッド: 自動最適（公式推奨）」を試し、発熱や安定性を比べたい場合は手動 2T〜4T を試してください（モデルが小さいため 6T〜8T では同期コストで逆効果になる場合があります）。")
        },
    )
    Lfm3AudioGgufEngine.ENGINE_ID -> BackendGuideInfo(
        title = "LFM3-Audio-2B (llama.cpp) の演算バックエンド",
        recommendedLabel = "CPU (ARMv9 i8mm) または GPU (Adreno OpenCL)",
        body = buildString {
            appendLine("【対応状況】")
            appendLine("• CPU: 対応（ARMv9 fp16+dotprod+i8mm、Q4_0 最速カーネル）。最も安定。")
            appendLine("• GPU (Adreno OpenCL): 対応（ggml-opencl 動的ロード）。Adreno 830/840 でバックボーンを GPU オフロード可能。失敗時は自動 CPU フォールバック。")
            appendLine("• NPU: 現ビルドでは未同梱（NPU を選んだ場合は自動で CPU 動作）。")
            appendLine()
            append("【チューニングの目安】")
            append("Q4_0 + mmproj-Q4_0 が最速・最小（約1.23GB）です。OpenCL 時はまず mmproj=CPU でバックボーンのみ GPU に載せ、CPU 6T/8T と TTFA/RTF を比べてみてください。")
        },
    )
    IrodoriCpuNativeEngine.ENGINE_ID -> BackendGuideInfo(
        title = "Irodori-TTS C++ の演算バックエンド",
        recommendedLabel = "CPUのみ（ARM64 NEON / i8mm / BF16）",
        body = "irodori-cpu は純 C++17 の ARM64 CPU 専用ランタイムです。NPU/GPU を選んでも内部では CPU（i8mm + Text BF16）で推論されます。8T または省電力 6T が推奨です。",
    )
    IrodoriTtsOnnxEngine.ENGINE_ID -> BackendGuideInfo(
        title = "Irodori-TTS (ONNX) の演算バックエンド",
        recommendedLabel = "CPUのみ（8T ハイブリッド MLAS + XNNPACK）",
        body = "Irodori ONNX は CPU（MLAS INT8 DiT + XNNPACK FP32 fast_decoder_24k、8スレッド）が最も安定かつ低遅延です。NPU (QNN HTP) や GPU も試せますが、モデル構成によっては CPU にフォールバックします。",
    )
    PhononTtsEngine.ENGINE_ID -> BackendGuideInfo(
        title = "Phonon 40M の演算バックエンド",
        recommendedLabel = "CPUのみ（ptts_ffi Q8）",
        body = "現在の libptts_ffi.so は Rust/CPU バックエンドで動作します（NPU は公式 QNN AAR 同梱時のみ）。CPU 2T〜4T が目安です。",
    )
    PokkaTtsEngine.ENGINE_ID -> BackendGuideInfo(
        title = "Pokka 1.0 / Pokka Mini の演算バックエンド",
        recommendedLabel = "CPUのみ（Rust NEON + DotProd Q8）",
        body = buildString {
            appendLine("【対応状況】")
            appendLine("• CPU: 対応（最速推奨）— Pure-Rust pokka-core の ARM64 NEON + DotProd (vdotq_s32) Q8 カーネル＋ストリーミング Vocos で 24 kHz 出力。")
            appendLine("• NPU / GPU: 未対応（公式ベンチマークでも Pokka Mini は CPU NEON が WebGPU より 2 倍以上高速なため、Android では CPU 4T〜6T が推奨です）。")
            appendLine()
            append("【日本語の読み精度】")
            append("pokka-core 本体に日本語 G2P が無いため、モデル管理で chibi-tts (約35MB) を併設すると Google Mecari / chibi-yomi の読み・ピッチアクセント (<ja:↓>/<ja:/>) を自動連携します。")
        },
    )
    ChibiTtsEngine.ENGINE_ID -> BackendGuideInfo(
        title = "chibi-tts の演算バックエンド",
        recommendedLabel = "CPUのみ（V8 WebAssembly SIMD）",
        body = "chibi-tts は Android JavaScriptEngine（V8 Wasm SIMD / Relaxed SIMD）上の CPU で動作します。NPU/GPU 設定は使用されません。",
    )
    SerifuTtsEngine.ENGINE_ID -> BackendGuideInfo(
        title = "Serifu TTS の演算バックエンドとライセンス",
        recommendedLabel = "CPUのみ（ONNX Runtime 4T 推奨）",
        body = buildString {
            appendLine("【対応状況】")
            appendLine("• CPU: 対応（公式設計）— Irodori-TTS v5-Small 蒸留の 30M 日本語専用モデル（text.onnx + 4ステップ step.onnx + Aratako Fast Decoder 24kHz）。CPU 4T で超高速動作。")
            appendLine("• NPU / GPU: 非対応（NPU/GPU を選択しても ONNX Runtime CPU で動作します）。")
            appendLine()
            appendLine("【日本語 G2P とアクセント指定】")
            appendLine("• Python 版の haqumei==0.12.4 の代わりに、Android では chibi-tts の Google Mecari / chibi-yomi（未配置時は同梱 JMdict reading.json）で文の読みとアクセントを自動推定します。")
            appendLine("• 明示アクセント指定: [橋|はし|2|が] / [箸|はし|1|が] / [端|はし|0|が] や、はし'が、serifu: h a sh i ] g a . で単語の起伏を厳密制御できます（声クローン・感情制御なし・日本語専用）。")
            appendLine()
            append("【ライセンス】")
            append(SerifuTtsEngine.LICENSE_CREDIT)
        },
    )
    Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID -> BackendGuideInfo(
        title = "LongTail-TTS 1.7B (MNN) の演算バックエンド",
        recommendedLabel = "CPU 4T 推奨（INT4 ~0.85x / INT8 ~1.74x）",
        body = buildString {
            appendLine("【対応状況】")
            appendLine("• CPU: 対応（推奨）— 4スレッド動作が最も安定します。INT4 は高速・省メモリ（PSS 約1.8GB）、INT8 は難読語・複合語のポーズ安定性重視（PSS 約2.6GB）。")
            appendLine("• GPU (OpenCL): 選択可能ですが、自己回帰デコードは CPU 4T の方が安定・低遅延です。NPU 選択時は CPU へフォールバックします。")
            appendLine()
            append("【読み前処理とライセンス】")
            append("漢字の原文から難読語・同形異音語を直接読むモデルのため、かな変換前処理は OFF 推奨です。モデル重み・組み込み話者 ref_audio は Sakana AI 非商用ライセンス（longtail-tts-nc）が適用されます。")
        },
    )
    Qwen3TtsMnnEngine.ENGINE_ID -> BackendGuideInfo(
        title = "Qwen3-TTS (MNN) の演算バックエンド",
        recommendedLabel = "CPU 4T 推奨（OpenCL 選択可）",
        body = "MNN Android ビルドは CPU（ARMv8.2）と OpenCL に対応しています（NPU 選択時は CPU へフォールバック）。Talker の数値安定性のため内部で FP32 精度・use_mmap=false で動作します。",
    )
    GoogleTtsSeedVcEngine.ENGINE_ID -> BackendGuideInfo(
        title = "Google音声 + Seed-VC の演算バックエンド",
        recommendedLabel = "NPU優先 (QNN HTP) または CPU",
        body = "Seed-VC ONNX フィルタ有効時は QNN HTP (NPU) または CPU を選択できます。パススルー（VC OFF）時は Android 標準 Google TTS をそのまま使用します。",
    )
    RemoteIrodoriServerEngine.ENGINE_ID -> BackendGuideInfo(
        title = "Irodori リモートの演算バックエンド",
        recommendedLabel = "リモートサーバー側で推論",
        body = "接続先サーバー（w-okada/irodori-tts-server）側で推論を行うため、端末の NPU/GPU/CPU 設定は使用されません。",
    )
    else -> BackendGuideInfo(
        title = "演算バックエンドについて",
        recommendedLabel = "エンジン既定",
        body = "各エンジンの対応状況に応じて NPU (QNN HTP) / GPU / CPU が選択されます。未対応のバックエンドを選んだ場合は自動的に CPU へフォールバックします。",
    )
}

private fun engineDisplayName(engineId: String): String = when (engineId) {
    "mock-pcm" -> "テスト音源 (Mock)"
    "google-tts-vc" -> "Google音声 + Seed-VC"
    "irodori-tts-onnx" -> "Irodori-TTS (ONNX)"
    "irodori-cpu-native" -> "Irodori-TTS C++ (v5 PDD-2step)"
    "irodori-remote-server" -> "Irodori-TTS リモート (w-okada)"
    "phonon-40m-ja" -> "Phonon 40M (日本語)"
    "neutts-mini-1" -> "NeuTTS Mini 1 (48ms・9言語)"
    "pokka-tts" -> "Pokka Mini / 1.0 (Apache-2.0・15/25言語)"
    "lfm3-audio-gguf" -> "LFM3-Audio-2B (llama.cpp・18言語)"
    "chibi-tts" -> "chibi-tts (yomi / Mecari)"
    "serifu-tts" -> "Serifu TTS (日本語・アクセント制御・6声)"
    "qwen3-tts-mnn" -> "Qwen3-TTS"
    "longtail-tts-mnn" -> "LongTail-TTS 1.7B (難読語特化・非商用)"
    "zonos3-mini-ggml" -> "Zonos3-Mini"
    "cosyvoice3-mnn" -> "CosyVoice3"
    else -> engineId
}
