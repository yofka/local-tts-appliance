package com.wearai.localtts.server.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.LanguageDetectionMode
import com.wearai.localtts.server.engine.LanguageRoutingTtsEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.RoutingLoadPolicy
import com.wearai.localtts.server.voice.EngineVoiceOption
import com.wearai.localtts.server.voice.VoiceCatalogUiState

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun MultilingualRoutingSection(
    params: EngineLaunchParams,
    voiceState: VoiceCatalogUiState,
    primaryEngineDisplayName: String,
    engineLabelProvider: (String) -> String,
    onParamsChange: (EngineLaunchParams) -> Unit,
    onLiveRoutingVoicesChanged: (enVoiceId: String?, esVoiceId: String?) -> Unit,
    onOpenManual: (anchor: String?) -> Unit = {},
    modifier: Modifier = Modifier,
) {
    Surface(
        shape = RoundedCornerShape(10.dp),
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.35f),
        border = BorderStroke(
            width = 1.dp,
            color = if (params.multilingualRoutingEnabled) {
                MaterialTheme.colorScheme.primary.copy(alpha = 0.55f)
            } else {
                MaterialTheme.colorScheme.outlineVariant
            },
        ),
        modifier = modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "多言語ルーティング（日本語 / 英・西 切替）",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = if (params.multilingualRoutingEnabled) {
                            "日本語: $primaryEngineDisplayName  /  英・西: ${engineLabelProvider(params.nonJaEngineId)}"
                        } else {
                            "OFF（すべての言語を主エンジン単体で処理）"
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Row(
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    TextButton(onClick = { onOpenManual(ManualLauncher.ANCHOR_CONCEPT) }) {
                        Text("? 使い方")
                    }
                    Switch(
                        checked = params.multilingualRoutingEnabled,
                        onCheckedChange = { enabled ->
                            onParamsChange(params.copy(multilingualRoutingEnabled = enabled))
                        },
                    )
                }
            }

            if (params.multilingualRoutingEnabled) {
                HorizontalDivider()

                // 1. Secondary (EN/ES) engine selector
                Text(
                    text = "英語・スペイン語 (en / es) 用エンジン",
                    style = MaterialTheme.typography.labelLarge,
                )
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    LanguageRoutingTtsEngine.SUPPORTED_NON_JA_ENGINES.forEach { eid ->
                        val isShared = eid == params.engineId
                        FilterChip(
                            selected = params.nonJaEngineId == eid,
                            onClick = {
                                val nextBackend = when (eid) {
                                    NeuTtsMiniEngine.ENGINE_ID, PokkaTtsEngine.ENGINE_ID -> EngineBackend.CPU
                                    Lfm3AudioGgufEngine.ENGINE_ID -> EngineBackend.CPU
                                    GoogleTtsSeedVcEngine.ENGINE_ID -> EngineBackend.QNN_HTP
                                    else -> EngineBackend.CPU
                                }
                                onParamsChange(
                                    params.copy(
                                        nonJaEngineId = eid,
                                        nonJaBackend = nextBackend,
                                        routingEnVoiceId = "",
                                        routingEsVoiceId = "",
                                    ),
                                )
                            },
                            label = {
                                Text(
                                    if (isShared) "${engineLabelProvider(eid)} (主と共有)" else engineLabelProvider(eid),
                                )
                            },
                        )
                    }
                }

                // Optional backend selector for secondary engine when distinct from primary
                val sharesSingle = params.nonJaEngineId == params.engineId
                if (!sharesSingle &&
                    params.nonJaEngineId != NeuTtsMiniEngine.ENGINE_ID &&
                    params.nonJaEngineId != PokkaTtsEngine.ENGINE_ID
                ) {
                    Text(
                        text = "英・西エンジンの演算バックエンド",
                        style = MaterialTheme.typography.labelMedium,
                    )
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        val backends = when (params.nonJaEngineId) {
                            Lfm3AudioGgufEngine.ENGINE_ID, "qwen3-tts-mnn" ->
                                listOf(EngineBackend.CPU to "CPU", EngineBackend.OPENCL to "GPU (OpenCL)")
                            GoogleTtsSeedVcEngine.ENGINE_ID ->
                                listOf(EngineBackend.QNN_HTP to "NPU (QNN HTP)", EngineBackend.CPU to "CPU")
                            else -> listOf(EngineBackend.CPU to "CPU")
                        }
                        backends.forEach { (backend, label) ->
                            FilterChip(
                                selected = params.nonJaBackend == backend,
                                onClick = { onParamsChange(params.copy(nonJaBackend = backend)) },
                                label = { Text(label) },
                            )
                        }
                    }
                }

                // 2. Load policy (Option A: Eager vs Option B: Lazy)
                if (!sharesSingle) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Text(
                            text = "英・西エンジンのロード方式",
                            style = MaterialTheme.typography.labelLarge,
                        )
                        ManualHelpDotButton(onClick = { onOpenManual(ManualLauncher.ANCHOR_LOAD) })
                    }
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        RoutingLoadPolicy.entries.forEach { policy ->
                            FilterChip(
                                selected = params.routingLoadPolicy == policy,
                                onClick = { onParamsChange(params.copy(routingLoadPolicy = policy)) },
                                label = { Text(policy.label) },
                            )
                        }
                    }
                } else {
                    Text(
                        text = "※日本語と英・西が同一エンジンのため、モデルを1つだけロードして言語・話者のみ切り替えます。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }

                // 3. Language detection mode (Option A: Pure Kotlin vs Option B: ML Kit)
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Text(
                        text = "言語自動判別方式（リクエスト未指定 / auto 時）",
                        style = MaterialTheme.typography.labelLarge,
                    )
                    ManualHelpDotButton(onClick = { onOpenManual(ManualLauncher.ANCHOR_DETECT) })
                }
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    LanguageDetectionMode.entries.forEach { mode ->
                        FilterChip(
                            selected = params.languageDetectionMode == mode,
                            onClick = { onParamsChange(params.copy(languageDetectionMode = mode)) },
                            label = { Text(mode.label) },
                        )
                    }
                }
                Text(
                    text = "※リクエストに language (ja/en/es) がある場合はそちらを優先し、未指定・auto 時のみ原稿から自動判別します。",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )

                // 4. EN / ES voice selectors for the chosen non-JA engine (live-switchable)
                val allNonJaVoices = voiceState.voicesFor(params.nonJaEngineId)
                val enVoices = filterVoicesForLanguage(allNonJaVoices, "en")
                val esVoices = filterVoicesForLanguage(allNonJaVoices, "es")

                if (enVoices.isNotEmpty()) {
                    Text(
                        text = "英語 (en) 話者（再起動なしで即時切替可）",
                        style = MaterialTheme.typography.labelMedium,
                    )
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        FilterChip(
                            selected = params.routingEnVoiceId.isBlank(),
                            onClick = {
                                onParamsChange(params.copy(routingEnVoiceId = ""))
                                onLiveRoutingVoicesChanged("", null)
                            },
                            label = { Text("自動 (${LanguageRoutingTtsEngine.defaultVoiceFor(params.nonJaEngineId, "en")})") },
                        )
                        enVoices.take(6).forEach { opt ->
                            FilterChip(
                                selected = params.routingEnVoiceId == opt.id,
                                onClick = {
                                    onParamsChange(params.copy(routingEnVoiceId = opt.id))
                                    onLiveRoutingVoicesChanged(opt.id, null)
                                },
                                label = { Text(opt.displayName) },
                            )
                        }
                    }
                }

                if (esVoices.isNotEmpty()) {
                    Text(
                        text = "スペイン語 (es) 話者（再起動なしで即時切替可）",
                        style = MaterialTheme.typography.labelMedium,
                    )
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        FilterChip(
                            selected = params.routingEsVoiceId.isBlank(),
                            onClick = {
                                onParamsChange(params.copy(routingEsVoiceId = ""))
                                onLiveRoutingVoicesChanged(null, "")
                            },
                            label = { Text("自動 (${LanguageRoutingTtsEngine.defaultVoiceFor(params.nonJaEngineId, "es")})") },
                        )
                        esVoices.take(6).forEach { opt ->
                            FilterChip(
                                selected = params.routingEsVoiceId == opt.id,
                                onClick = {
                                    onParamsChange(params.copy(routingEsVoiceId = opt.id))
                                    onLiveRoutingVoicesChanged(null, opt.id)
                                },
                                label = { Text(opt.displayName) },
                            )
                        }
                    }
                }
            }
        }
    }
}

private fun filterVoicesForLanguage(
    voices: List<EngineVoiceOption>,
    targetIso2: String,
): List<EngineVoiceOption> = voices.filter { opt ->
    opt.isInstalled &&
        (opt.language.equals(targetIso2, ignoreCase = true) ||
            opt.locale.startsWith(targetIso2, ignoreCase = true))
}

@Composable
internal fun ManualHelpDotButton(
    onClick: () -> Unit,
    label: String = "?",
) {
    IconButton(
        onClick = onClick,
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
                    text = label,
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.Bold,
                    color = MaterialTheme.colorScheme.primary,
                )
            }
        }
    }
}
