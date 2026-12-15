package com.wearai.localtts.server.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import com.wearai.localtts.protocol.SynthesisMetrics
import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.TtsEngine
import com.wearai.localtts.server.net.DeviceTelemetrySnapshot
import com.wearai.localtts.server.net.TtsWebSocketServer
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File

data class ServerUiState(
    val isRunning: Boolean = false,
    val port: Int = TtsProtocolConstants.DEFAULT_PORT,
    val activeEngineId: String = "mock-pcm",
    val activeBackend: EngineBackend = EngineBackend.QNN_HTP,
    val activeVoiceId: String = VoiceProfileStore.DEFAULT_MOCK_VOICE_ID,
    val availableEngines: List<String> = listOf(
        "mock-pcm",
        IrodoriTtsOnnxEngine.ENGINE_ID,
        "qwen3-tts-mnn",
        "zonos3-mini-ggml",
        "cosyvoice3-mnn",
    ),
    val connectionCount: Int = 0,
    val telemetry: DeviceTelemetrySnapshot = DeviceTelemetrySnapshot(),
    val lastMetrics: SynthesisMetrics? = null,
    val runtimeDiagnostics: String = "",
    val statusMessage: String = "Stopped",
)

/**
 * Dedicated Foreground Service keeping Galaxy S26 Ultra (Terminal B) awake as an
 * always-warm local TTS appliance with Partial WakeLock and live USB/Wi-Fi telemetry.
 */
class TtsForegroundService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private lateinit var watchdog: ThermalMemoryWatchdog
    private lateinit var voiceStore: VoiceProfileStore
    private val engineRegistry = EngineRegistry()

    private var wakeLock: PowerManager.WakeLock? = null
    private var activeEngine: TtsEngine? = null
    private var webSocketServer: TtsWebSocketServer? = null
    private var telemetryJob: Job? = null

    override fun onCreate() {
        super.onCreate()
        watchdog = ThermalMemoryWatchdog(this)
        voiceStore = VoiceProfileStore(File(filesDir, "voices").apply { mkdirs() })
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopAppliance()
                stopSelf()
                return START_NOT_STICKY
            }
            else -> {
                val engineId = intent?.getStringExtra(EXTRA_ENGINE_ID) ?: "mock-pcm"
                val backendName = intent?.getStringExtra(EXTRA_BACKEND) ?: EngineBackend.QNN_HTP.name
                val backend = runCatching { EngineBackend.valueOf(backendName) }.getOrDefault(EngineBackend.QNN_HTP)
                val port = intent?.getIntExtra(EXTRA_PORT, TtsProtocolConstants.DEFAULT_PORT)
                    ?: TtsProtocolConstants.DEFAULT_PORT
                startForegroundWithNotification("Starting Local TTS ($engineId / ${backend.name})...")
                startAppliance(engineId, backend, port)
                return START_STICKY
            }
        }
    }

    override fun onDestroy() {
        stopAppliance()
        serviceScope.cancel()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun startAppliance(engineId: String, backend: EngineBackend, port: Int) {
        serviceScope.launch {
            stopApplianceInternal()
            acquireWakeLock()

            _state.value = _state.value.copy(
                isRunning = false,
                activeEngineId = engineId,
                activeBackend = backend,
                port = port,
                runtimeDiagnostics = "",
                statusMessage = "Initializing $engineId (${backend.name})...",
            )

            try {
                val engine = engineRegistry.create(engineId)
                val modelDir = File(filesDir, "models/$engineId")
                val cacheDir = File(filesDir, "runtime_cache").apply { mkdirs() }

                engine.initialize(
                    modelDir = if (modelDir.isDirectory) modelDir else null,
                    config = EngineRuntimeConfig(
                        preferredBackend = backend,
                        gpuCacheDir = cacheDir,
                    ),
                )
                voiceStore.scanDirectory()
                val voiceProfile = voiceStore.get("default")
                if (!engine.capabilities.requiresReferenceAudio || voiceProfile.referenceWavPath != null) {
                    engine.loadVoiceProfile(voiceProfile)
                }

                val server = TtsWebSocketServer(
                    port = port,
                    engineProvider = { engine },
                    voiceStore = voiceStore,
                    telemetryProvider = { watchdog.snapshot() },
                )
                server.start(wait = false)

                activeEngine = engine
                webSocketServer = server

                val diagnostics = (engine as? IrodoriTtsOnnxEngine)?.runtimeDiagnostics.orEmpty()
                val snap = watchdog.snapshot()
                _state.value = _state.value.copy(
                    isRunning = true,
                    activeEngineId = engine.id,
                    activeBackend = backend,
                    activeVoiceId = voiceStore.activeVoiceId,
                    telemetry = snap,
                    runtimeDiagnostics = diagnostics,
                    statusMessage = "Listening on :$port (${backend.name})",
                )
                updateNotification(buildEndpointSummary(snap.localAddresses, port))

                telemetryJob = serviceScope.launch {
                    while (isActive) {
                        val currentSnap = watchdog.snapshot()
                        _state.value = _state.value.copy(
                            telemetry = currentSnap,
                            connectionCount = server.connectionCount.value,
                            lastMetrics = server.lastMetrics.value,
                        )
                        delay(2_000L)
                    }
                }
            } catch (t: Throwable) {
                _state.value = _state.value.copy(
                    isRunning = false,
                    statusMessage = "Error: ${t.message}",
                )
                updateNotification("Error: ${t.message}")
            }
        }
    }

    private fun stopAppliance() {
        serviceScope.launch {
            stopApplianceInternal()
            _state.value = _state.value.copy(
                isRunning = false,
                connectionCount = 0,
                statusMessage = "Stopped",
            )
        }
    }

    private suspend fun stopApplianceInternal() {
        telemetryJob?.cancel()
        telemetryJob = null
        webSocketServer?.stop()
        webSocketServer = null
        activeEngine?.release()
        activeEngine = null
        releaseWakeLock()
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "LocalTtsAppliance::ServerWakeLock").apply {
            setReferenceCounted(false)
            acquire()
        }
    }

    private fun releaseWakeLock() {
        runCatching {
            if (wakeLock?.isHeld == true) wakeLock?.release()
        }
        wakeLock = null
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Local TTS Appliance",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Keeps Galaxy S26 Ultra TTS server warm for USB/Wi-Fi streaming"
        }
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(content: String): Notification {
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Local TTS Appliance")
            .setContentText(content)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .build()
    }

    private fun startForegroundWithNotification(content: String) {
        val notification = buildNotification(content)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun updateNotification(content: String) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIFICATION_ID, buildNotification(content))
    }

    companion object {
        const val CHANNEL_ID = "local_tts_server_channel"
        const val NOTIFICATION_ID = 8765
        const val ACTION_START = "com.wearai.localtts.server.START"
        const val ACTION_STOP = "com.wearai.localtts.server.STOP"
        const val EXTRA_ENGINE_ID = "engine_id"
        const val EXTRA_BACKEND = "backend"
        const val EXTRA_PORT = "port"

        private val _state = MutableStateFlow(ServerUiState())
        val state: StateFlow<ServerUiState> = _state.asStateFlow()

        fun buildEndpointSummary(addresses: List<String>, port: Int): String {
            val primary = addresses.firstOrNull()?.substringAfter(":") ?: "0.0.0.0"
            return "ws://$primary:$port${TtsProtocolConstants.WS_STREAM_PATH}"
        }
    }
}
