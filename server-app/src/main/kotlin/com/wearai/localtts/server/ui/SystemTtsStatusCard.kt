package com.wearai.localtts.server.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.systemtts.AutoDetectEngineSelector
import com.wearai.localtts.server.systemtts.IdleUnloadOption
import com.wearai.localtts.server.systemtts.SystemTtsRuntimeState
import com.wearai.localtts.server.systemtts.SystemTtsRuntimeStatus

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun SystemTtsStatusCard(
    systemTtsState: SystemTtsRuntimeState,
    draftParams: EngineLaunchParams,
    isPreferredEngine: Boolean,
    preferredEnginePackage: String,
    openedFromSystemTtsSettings: Boolean,
    systemTtsTestLog: String,
    onOpenAndroidTtsSettings: () -> Unit,
    onApplyCurrentConfig: (EngineLaunchParams) -> Unit,
    onResetAutoDetect: () -> Unit,
    onSelectIdleUnloadTimeout: (Long) -> Unit,
    onReleaseOnDemandEngine: () -> Unit,
    onRunSystemTtsApiTest: () -> Unit,
    onOpenModelManager: () -> Unit,
    onDismissSettingsBanner: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val cardColors = if (openedFromSystemTtsSettings) {
        CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.45f))
    } else {
        CardDefaults.cardColors()
    }

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = cardColors,
    ) {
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
                    text = "Android標準TTSエンジン",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                )
                Surface(
                    shape = MaterialTheme.shapes.small,
                    color = if (isPreferredEngine) {
                        MaterialTheme.colorScheme.primaryContainer
                    } else {
                        MaterialTheme.colorScheme.surfaceVariant
                    },
                ) {
                    Text(
                        text = if (isPreferredEngine) "優先エンジンに設定済み" else "未設定",
                        color = if (isPreferredEngine) {
                            MaterialTheme.colorScheme.onPrimaryContainer
                        } else {
                            MaterialTheme.colorScheme.onSurfaceVariant
                        },
                        style = MaterialTheme.typography.labelMedium,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                    )
                }
            }

            if (openedFromSystemTtsSettings) {
                Surface(
                    shape = MaterialTheme.shapes.small,
                    color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.7f),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "Android TTS設定から開きました。下の「TTSエンジン・モデル切替」で希望のエンジン・声質を選び、「この設定をシステムTTSに適用」を押してください。",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            modifier = Modifier.weight(1f),
                        )
                        TextButton(onClick = onDismissSettingsBanner) {
                            Text("閉じる")
                        }
                    }
                }
            }

            val currentPreferredLabel = when {
                isPreferredEngine -> "本アプリ (ローカルTTS)"
                preferredEnginePackage == "com.google.android.tts" -> "Google 音声認識と音声合成 ($preferredEnginePackage)"
                preferredEnginePackage.isNotBlank() -> preferredEnginePackage
                else -> "未検出"
            }
            Text(
                text = "OS優先エンジン: $currentPreferredLabel",
                style = MaterialTheme.typography.bodySmall,
            )

            val engineLabel = if (systemTtsState.activeEngineId.isNotBlank()) {
                val modeTag = if (systemTtsState.isAutoDetected) "自動検出" else "明示設定"
                val detail = systemTtsState.compactTag.takeIf { it.isNotBlank() }?.let { " ($it)" }.orEmpty()
                "${systemTtsState.activeEngineId}$detail [$modeTag]"
            } else {
                "未検出（モデル未配置）"
            }
            Text(
                text = "使用エンジン: $engineLabel",
                style = MaterialTheme.typography.bodySmall,
                fontFamily = FontFamily.Monospace,
            )

            val runtimeLine = buildString {
                append("稼働状態: ").append(systemTtsState.status.label)
                if (systemTtsState.utteranceCount > 0L) {
                    append(" | 発話回数: ").append(systemTtsState.utteranceCount)
                }
                systemTtsState.lastTtfaMs?.let { ttfa ->
                    append(" | 直近TTFA: ").append(ttfa).append("ms")
                }
            }
            Text(
                text = runtimeLine,
                style = MaterialTheme.typography.bodySmall,
            )

            Text(
                text = "自動検出順: ${AutoDetectEngineSelector.AUTO_DETECT_PRIORITY_LABEL}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            if (systemTtsState.lastNote.isNotBlank() && systemTtsState.status != SystemTtsRuntimeStatus.ERROR) {
                Text(
                    text = systemTtsState.lastNote,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            if (systemTtsState.lastErrorMessage.isNotBlank()) {
                Surface(
                    shape = MaterialTheme.shapes.small,
                    color = MaterialTheme.colorScheme.errorContainer,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier.padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Text(
                            text = systemTtsState.lastErrorMessage,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                            style = MaterialTheme.typography.bodySmall,
                        )
                        OutlinedButton(onClick = onOpenModelManager) {
                            Text("モデル管理を開く")
                        }
                    }
                }
            }

            Text(
                text = "自動ロード時のメモリ解放",
                style = MaterialTheme.typography.labelLarge,
            )
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                val activeOption = IdleUnloadOption.fromTimeoutMs(systemTtsState.idleUnloadTimeoutMs)
                IdleUnloadOption.entries.forEach { opt ->
                    FilterChip(
                        selected = activeOption == opt,
                        onClick = { onSelectIdleUnloadTimeout(opt.timeoutMs) },
                        label = { Text(opt.label) },
                    )
                }
            }

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Button(onClick = onOpenAndroidTtsSettings) {
                    Text(if (isPreferredEngine) "Android TTS設定を開く" else "優先エンジンに設定する")
                }
                OutlinedButton(onClick = { onApplyCurrentConfig(draftParams) }) {
                    Text("この設定をシステムTTSに適用")
                }
                OutlinedButton(onClick = onRunSystemTtsApiTest) {
                    Text("標準TTS APIテスト再生")
                }
                if (systemTtsState.hasOnDemandLoadedEngine) {
                    OutlinedButton(onClick = onReleaseOnDemandEngine) {
                        Text("メモリ解放")
                    }
                }
                if (systemTtsState.hasExplicitConfig) {
                    TextButton(onClick = onResetAutoDetect) {
                        Text("自動検出に戻す")
                    }
                }
            }

            if (systemTtsTestLog.isNotBlank()) {
                Text(
                    text = systemTtsTestLog,
                    fontFamily = FontFamily.Monospace,
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
    }
}
