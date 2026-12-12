package com.wearai.localtts.server.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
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
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.server.service.ServerUiState

@Composable
fun ServerDashboardScreen(
    state: ServerUiState,
    batteryOptIgnored: Boolean,
    onStartServer: (engineId: String) -> Unit,
    onStopServer: () -> Unit,
    onRequestBatteryExemption: () -> Unit,
    onRunLocalSelfTest: () -> Unit,
    selfTestLog: String,
) {
    var selectedEngine by remember(state.activeEngineId) { mutableStateOf(state.activeEngineId) }

    Scaffold { padding ->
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
                    Text("TTS Engine", style = MaterialTheme.typography.titleMedium)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        state.availableEngines.take(2).forEach { id ->
                            FilterChip(
                                selected = selectedEngine == id,
                                onClick = { selectedEngine = id },
                                label = { Text(id) },
                            )
                        }
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            onClick = { onStartServer(selectedEngine) },
                            enabled = !state.isRunning,
                        ) { Text("Start Server") }
                        OutlinedButton(
                            onClick = onStopServer,
                            enabled = state.isRunning,
                        ) { Text("Stop") }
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
