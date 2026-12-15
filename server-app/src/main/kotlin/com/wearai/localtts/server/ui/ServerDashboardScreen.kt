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
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.service.ServerUiState

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ServerDashboardScreen(
    state: ServerUiState,
    batteryOptIgnored: Boolean,
    onStartServer: (engineId: String, backend: EngineBackend, vcEnabled: Boolean, vcPreserveF0: Boolean) -> Unit,
    onStopServer: () -> Unit,
    onRequestBatteryExemption: () -> Unit,
    onRunLocalSelfTest: () -> Unit,
    selfTestLog: String,
) {
    var selectedEngine by remember(state.activeEngineId) { mutableStateOf(state.activeEngineId) }
    var selectedBackend by remember(state.activeBackend) { mutableStateOf(state.activeBackend) }
    var vcEnabled by remember(state.vcFilterEnabled) { mutableStateOf(state.vcFilterEnabled) }
    var vcPreserveF0 by remember(state.vcPreserveF0) { mutableStateOf(state.vcPreserveF0) }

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
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        state.availableEngines.take(4).forEach { id ->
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
                            onClick = { onStartServer(selectedEngine, selectedBackend, vcEnabled, vcPreserveF0) },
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
