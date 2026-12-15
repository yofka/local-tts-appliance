package com.wearai.localtts.server.ui

import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.lifecycleScope
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.service.ThermalMemoryWatchdog
import com.wearai.localtts.server.service.TtsForegroundService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : ComponentActivity() {

    private lateinit var watchdog: ThermalMemoryWatchdog
    private var selfTestLog by mutableStateOf("")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        watchdog = ThermalMemoryWatchdog(this)

        setContent {
            MaterialTheme {
                val state by TtsForegroundService.state.collectAsState()
                ServerDashboardScreen(
                    state = state,
                    batteryOptIgnored = watchdog.isIgnoringBatteryOptimizations(),
                    onStartServer = { engineId, backend ->
                        val intent = Intent(this, TtsForegroundService::class.java).apply {
                            action = TtsForegroundService.ACTION_START
                            putExtra(TtsForegroundService.EXTRA_ENGINE_ID, engineId)
                            putExtra(TtsForegroundService.EXTRA_BACKEND, backend.name)
                        }
                        startForegroundService(intent)
                    },
                    onStopServer = {
                        val intent = Intent(this, TtsForegroundService::class.java).apply {
                            action = TtsForegroundService.ACTION_STOP
                        }
                        startService(intent)
                    },
                    onRequestBatteryExemption = {
                        val intent = Intent(
                            Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                            Uri.parse("package:$packageName"),
                        )
                        startActivity(intent)
                    },
                    onRunLocalSelfTest = { runLocalPlaybackSelfTest() },
                    selfTestLog = selfTestLog,
                )
            }
        }
    }

    private fun runLocalPlaybackSelfTest() {
        lifecycleScope.launch(Dispatchers.IO) {
            selfTestLog = "Synthesizing local test tone..."
            val engine = MockPcmTtsEngine()
            engine.initialize(null, EngineRuntimeConfig())
            val sr = engine.capabilities.nativeSampleRate
            val minBuf = AudioTrack.getMinBufferSize(
                sr,
                AudioFormat.CHANNEL_OUT_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(sr / 5)

            val track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANT)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build(),
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setSampleRate(sr)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .build(),
                )
                .setBufferSizeInBytes(minBuf * 2)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()

            track.play()
            var chunks = 0
            val t0 = System.nanoTime()
            var ttfa = -1L
            engine.synthesizeStream(
                EngineSynthesisRequest(uttId = "self-test", segIndex = 0, text = "テスト音声です。"),
                AtomicBoolean(false),
            ).collect { chunk ->
                if (ttfa < 0L) ttfa = (System.nanoTime() - t0) / 1_000_000L
                track.write(chunk.pcmBytes, 0, chunk.pcmBytes.size)
                chunks++
            }
            track.stop()
            track.release()
            engine.release()
            selfTestLog = "Self-test OK: TTFA=${ttfa}ms, chunks=$chunks (${sr}Hz)"
        }
    }
}
