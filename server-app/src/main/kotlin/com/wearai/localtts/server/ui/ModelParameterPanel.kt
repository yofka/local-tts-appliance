package com.wearai.localtts.server.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.wearai.localtts.server.engine.ChibiReaderMode
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriBenchmarkPreset
import com.wearai.localtts.server.engine.IrodoriBenchmarkPresets
import com.wearai.localtts.server.engine.IrodoriCpuBenchmarkPresets
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriModelVariant
import com.wearai.localtts.server.engine.IrodoriPresetDivision
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.Lfm3BenchmarkPreset
import com.wearai.localtts.server.engine.Lfm3BenchmarkPresets
import com.wearai.localtts.server.engine.Lfm3PresetDivision
import com.wearai.localtts.server.engine.LongTailBenchmarkPresets
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.PokkaModelVariant
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.Qwen3TtsMnnEngine
import com.wearai.localtts.server.engine.Qwen3JaReadingMode
import com.wearai.localtts.server.engine.RemoteIrodoriServerEngine
import com.wearai.localtts.server.engine.SeedVcCfgMode
import com.wearai.localtts.server.engine.SamplingConfig
import com.wearai.localtts.server.engine.SerifuTtsEngine
import kotlin.math.roundToInt

/**
 * Renders model-specific parameter controls (sliders & chips) tailored to the currently
 * selected TTS engine in [params].
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ModelParameterPanel(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
    modifier: Modifier = Modifier,
    installedModelFiles: List<String> = emptyList(),
) {
    Column(
        modifier = modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        HorizontalDivider()
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "モデル固有パラメータ (${params.engineId})",
                style = MaterialTheme.typography.labelLarge,
            )
            TextButton(
                onClick = {
                    onChange(
                        EngineLaunchParams.recommendedForEngine(
                            engineId = params.engineId,
                            fallbackBackend = params.backend,
                        ),
                    )
                },
            ) {
                Text("デフォルトに戻す")
            }
        }

        when (params.engineId) {
            IrodoriTtsOnnxEngine.ENGINE_ID -> IrodoriParamsSection(params, onChange)
            IrodoriCpuNativeEngine.ENGINE_ID -> IrodoriCpuNativeParamsSection(params, onChange)
            RemoteIrodoriServerEngine.ENGINE_ID -> RemoteIrodoriParamsSection(params, onChange)
            GoogleTtsSeedVcEngine.ENGINE_ID -> GoogleSeedVcParamsSection(params, onChange)
            PhononTtsEngine.ENGINE_ID -> PhononParamsSection(params, onChange)
            NeuTtsMiniEngine.ENGINE_ID -> NeuTtsParamsSection(params, onChange)
            PokkaTtsEngine.ENGINE_ID -> PokkaParamsSection(params, installedModelFiles, onChange)
            Lfm3AudioGgufEngine.ENGINE_ID -> Lfm3AudioParamsSection(params, installedModelFiles, onChange)
            ChibiTtsEngine.ENGINE_ID -> ChibiParamsSection(params, onChange)
            SerifuTtsEngine.ENGINE_ID -> SerifuParamsSection(params, onChange)
            Qwen3TtsMnnEngine.ENGINE_ID,
            Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID,
            "zonos3-mini-ggml",
            "cosyvoice3-mnn",
            -> AutoregressiveLlmParamsSection(params, onChange)
            else -> BasicEngineParamsSection(params, onChange)
        }

        Text(
            text = "適用タグ: ${params.compactTag()}",
            fontFamily = FontFamily.Monospace,
            style = MaterialTheme.typography.bodySmall,
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun IrodoriParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    IrodoriBenchmarkPresetSelector(params = params, onChange = onChange)
    HorizontalDivider()

    Text("Irodori モデル種別", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        IrodoriModelVariant.entries.forEach { variant ->
            FilterChip(
                selected = params.irodoriVariantId == variant.id,
                onClick = {
                    onChange(
                        params.copy(
                            irodoriVariantId = variant.id,
                            irodoriSteps = variant.defaultSteps,
                        ),
                    )
                },
                label = { Text(variant.displayName) },
            )
        }
    }

    Text("デコーダ・ストリーミング設定", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        FilterChip(
            selected = params.preferDistilledDecoder,
            onClick = {
                onChange(
                    params.copy(
                        preferDistilledDecoder = true,
                        streamingDecodeEnabled = true,
                        irodoriStreamChunkFrames = 15,
                        irodoriStreamOverlapFrames = 4,
                    ),
                )
            },
            label = { Text("高速デコーダ 24kHz (Fast/蒸留)") },
        )
        FilterChip(
            selected = !params.preferDistilledDecoder,
            onClick = {
                onChange(
                    params.copy(
                        preferDistilledDecoder = false,
                        streamingDecodeEnabled = false,
                    ),
                )
            },
            label = { Text("標準デコーダ 48kHz") },
        )
        FilterChip(
            selected = params.streamingDecodeEnabled,
            onClick = { onChange(params.copy(streamingDecodeEnabled = !params.streamingDecodeEnabled)) },
            label = { Text(if (params.streamingDecodeEnabled) "逐次デコード: ON" else "逐次デコード: OFF") },
        )
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "日本語正規化: ON" else "日本語正規化: OFF") },
        )
    }

    ParameterSliderRow(
        label = "拡散ステップ数 (DiT Steps)",
        valueText = "${params.irodoriSteps} ステップ",
        value = params.irodoriSteps.toFloat(),
        valueRange = 1f..20f,
        steps = 18,
        onValueChange = { onChange(params.copy(irodoriSteps = it.roundToInt().coerceIn(1, 20))) },
    )

    ParameterSliderRow(
        label = "ガイダンス強度 (CFG Scale)",
        valueText = "%.1f".format(params.irodoriCfgScale),
        value = params.irodoriCfgScale,
        valueRange = 1.0f..5.0f,
        steps = 39,
        onValueChange = {
            val rounded = (it * 10f).roundToInt() / 10f
            onChange(params.copy(irodoriCfgScale = rounded.coerceIn(1.0f, 5.0f)))
        },
    )

    if (params.streamingDecodeEnabled) {
        ParameterSliderRow(
            label = "逐次デコード窓",
            valueText = "${params.irodoriStreamChunkFrames} フレーム (約${"%.1f".format(params.irodoriStreamChunkFrames / 25f)}秒)",
            value = params.irodoriStreamChunkFrames.toFloat(),
            valueRange = 10f..60f,
            steps = 9,
            onValueChange = {
                val snapped = ((it / 5f).roundToInt() * 5).coerceIn(10, 60)
                onChange(params.copy(irodoriStreamChunkFrames = snapped))
            },
        )
    }

    CpuThreadsRow(
        cpuThreads = params.cpuThreads,
        onSelect = { onChange(params.copy(cpuThreads = it)) },
        options = listOf(4, 5, 6, 8),
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun IrodoriCpuNativeParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    IrodoriCpuBenchmarkPresetSelector(params = params, onChange = onChange)
    HorizontalDivider()

    Text("演算精度 (irodori-cpu ARM64 NEON/i8mm/BF16)", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        val precOptions = listOf(
            "int8,text=bf16" to "INT8 + Text BF16 (最速・推奨)",
            "int8" to "INT8 (Text FP32)",
            "int8,text=int8" to "INT8 + Text INT8",
            "int8,attention=bf16" to "INT8 + BF16 Attn",
            "bf16" to "BF16",
            "f32" to "FP32",
        )
        precOptions.forEach { (value, label) ->
            FilterChip(
                selected = params.irodoriCpuPrecision.equals(value, ignoreCase = true),
                onClick = { onChange(params.copy(irodoriCpuPrecision = value)) },
                label = { Text(label) },
            )
        }
    }

    Text("デコーダ・メモリ設定", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        FilterChip(
            selected = params.preferDistilledDecoder,
            onClick = { onChange(params.copy(preferDistilledDecoder = true)) },
            label = { Text("fast-24k.gguf (高速24kHz)") },
        )
        FilterChip(
            selected = !params.preferDistilledDecoder,
            onClick = { onChange(params.copy(preferDistilledDecoder = false)) },
            label = { Text("内蔵デコーダ (48kHz)") },
        )
        FilterChip(
            selected = params.irodoriCpuLowMemory,
            onClick = { onChange(params.copy(irodoriCpuLowMemory = !params.irodoriCpuLowMemory)) },
            label = { Text(if (params.irodoriCpuLowMemory) "省メモリ: ON" else "省メモリ: OFF (常駐最速)") },
        )
    }

    CpuThreadsRow(
        cpuThreads = params.cpuThreads,
        onSelect = { onChange(params.copy(cpuThreads = it)) },
        options = listOf(4, 5, 6, 8),
    )
}

@Composable
private fun IrodoriCpuBenchmarkPresetSelector(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    val activePreset = IrodoriCpuBenchmarkPresets.findMatching(params)

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(
            text = "実測最速プリセット（v5 PDD-2step 上位3組・ワンタッチ選択）",
            style = MaterialTheme.typography.labelLarge,
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            IrodoriCpuBenchmarkPresets.TOP_3.forEach { preset ->
                val selected = preset.id == activePreset?.id
                Surface(
                    modifier = Modifier
                        .weight(1f)
                        .clickable { onChange(preset.applyTo(params)) },
                    shape = RoundedCornerShape(10.dp),
                    color = if (selected) {
                        MaterialTheme.colorScheme.primaryContainer
                    } else {
                        MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f)
                    },
                    border = BorderStroke(
                        width = if (selected) 1.5.dp else 1.dp,
                        color = if (selected) {
                            MaterialTheme.colorScheme.primary
                        } else {
                            MaterialTheme.colorScheme.outlineVariant
                        },
                    ),
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 7.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        Text(
                            text = preset.shortTitle,
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Bold,
                            color = if (selected) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurface
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = preset.specLine,
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            color = if (selected) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = preset.metricsBadge,
                            style = MaterialTheme.typography.labelSmall,
                            color = if (selected) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }
        }
        Text(
            text = if (activePreset != null) {
                "選択中: ${activePreset.shortTitle} — ${activePreset.summary}"
            } else {
                "選択中: カスタム設定（手動調整中）"
            },
            style = MaterialTheme.typography.bodySmall,
            color = if (activePreset != null) {
                MaterialTheme.colorScheme.primary
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun RemoteIrodoriParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    Text("w-okada/irodori-tts-server 接続先 (LAN / USB)", style = MaterialTheme.typography.labelMedium)
    OutlinedTextField(
        value = params.remoteIrodoriBaseUrl,
        onValueChange = { onChange(params.copy(remoteIrodoriBaseUrl = it)) },
        label = { Text("サーバーURL (例: http://192.168.1.50:18889)") },
        singleLine = true,
        modifier = Modifier.fillMaxWidth(),
    )
    OutlinedTextField(
        value = params.remoteIrodoriToken,
        onValueChange = { onChange(params.copy(remoteIrodoriToken = it)) },
        label = { Text("Bearer トークン (任意)") },
        singleLine = true,
        modifier = Modifier.fillMaxWidth(),
    )
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        FilterChip(
            selected = params.remoteIrodoriSplit,
            onClick = { onChange(params.copy(remoteIrodoriSplit = !params.remoteIrodoriSplit)) },
            label = { Text(if (params.remoteIrodoriSplit) "サーバー側文分割: ON" else "サーバー側文分割: OFF") },
        )
    }
    ParameterSliderRow(
        label = "話速 (Speed)",
        valueText = "%.2fx".format(params.remoteIrodoriSpeed),
        value = params.remoteIrodoriSpeed,
        valueRange = 0.5f..1.8f,
        steps = 25,
        onValueChange = {
            val snapped = ((it * 20f).roundToInt() / 20f).coerceIn(0.5f, 1.8f)
            onChange(params.copy(remoteIrodoriSpeed = snapped))
        },
    )
}

@Composable
private fun IrodoriBenchmarkPresetSelector(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    val activePreset = IrodoriBenchmarkPresets.findMatching(params)

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(
            text = "実測最速プリセット（ワンタッチ選択）",
            style = MaterialTheme.typography.labelLarge,
        )

        IrodoriPresetDivisionRow(
            division = IrodoriPresetDivision.DIVISION_A,
            presets = IrodoriBenchmarkPresets.DIVISION_A,
            activePresetId = activePreset?.id,
            onSelect = { preset -> onChange(preset.applyTo(params)) },
        )

        IrodoriPresetDivisionRow(
            division = IrodoriPresetDivision.DIVISION_B,
            presets = IrodoriBenchmarkPresets.DIVISION_B,
            activePresetId = activePreset?.id,
            onSelect = { preset -> onChange(preset.applyTo(params)) },
        )

        Text(
            text = if (activePreset != null) {
                "選択中: ${activePreset.shortTitle} — ${activePreset.summary}"
            } else {
                "選択中: カスタム設定（手動調整中）"
            },
            style = MaterialTheme.typography.bodySmall,
            color = if (activePreset != null) {
                MaterialTheme.colorScheme.primary
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
        )
    }
}

@Composable
private fun IrodoriPresetDivisionRow(
    division: IrodoriPresetDivision,
    presets: List<IrodoriBenchmarkPreset>,
    activePresetId: String?,
    onSelect: (IrodoriBenchmarkPreset) -> Unit,
) {
    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Text(
            text = "${division.title}（${division.subtitle}）",
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            presets.forEach { preset ->
                val selected = preset.id == activePresetId
                Surface(
                    modifier = Modifier
                        .weight(1f)
                        .clickable { onSelect(preset) },
                    shape = RoundedCornerShape(10.dp),
                    color = if (selected) {
                        MaterialTheme.colorScheme.primaryContainer
                    } else {
                        MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f)
                    },
                    border = BorderStroke(
                        width = if (selected) 1.5.dp else 1.dp,
                        color = if (selected) {
                            MaterialTheme.colorScheme.primary
                        } else {
                            MaterialTheme.colorScheme.outlineVariant
                        },
                    ),
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 7.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        Text(
                            text = preset.shortTitle,
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Bold,
                            color = if (selected) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurface
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = preset.specLine,
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            color = if (selected) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = preset.metricsBadge,
                            style = MaterialTheme.typography.labelSmall,
                            color = if (selected) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun GoogleSeedVcParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    Text("Google音声 + Seed-VC 変換フィルタ", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        FilterChip(
            selected = params.vcFilterEnabled,
            onClick = { onChange(params.copy(vcFilterEnabled = true)) },
            label = { Text("Seed-VC 変換 ON") },
        )
        FilterChip(
            selected = !params.vcFilterEnabled,
            onClick = { onChange(params.copy(vcFilterEnabled = false)) },
            label = { Text("パススルー (生Google音声)") },
        )
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "日本語正規化: ON" else "日本語正規化: OFF") },
        )
    }

    if (params.vcFilterEnabled) {
        Text("Seed-VC 推論速度 / CFG モード", style = MaterialTheme.typography.labelMedium)
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            SeedVcCfgMode.entries.forEach { mode ->
                FilterChip(
                    selected = params.vcCfgMode == mode,
                    onClick = { onChange(params.copy(vcCfgMode = mode)) },
                    label = { Text(mode.label) },
                )
            }
        }
        Text("参照プロンプト長上限（短いほど高速）", style = MaterialTheme.typography.labelMedium)
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            listOf(1.5f, 2.0f, 3.0f, 5.0f).forEach { sec ->
                FilterChip(
                    selected = kotlin.math.abs(params.vcMaxPromptSec - sec) < 0.05f,
                    onClick = { onChange(params.copy(vcMaxPromptSec = sec)) },
                    label = { Text("${"%.1f".format(sec)}秒") },
                )
            }
        }
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            FilterChip(
                selected = params.vcPreferFp16Vocoder,
                onClick = { onChange(params.copy(vcPreferFp16Vocoder = true)) },
                label = { Text("Vocoder: FP16優先") },
            )
            FilterChip(
                selected = !params.vcPreferFp16Vocoder,
                onClick = { onChange(params.copy(vcPreferFp16Vocoder = false)) },
                label = { Text("Vocoder: INT8") },
            )
            FilterChip(
                selected = !params.vcPreserveF0,
                onClick = { onChange(params.copy(vcPreserveF0 = false)) },
                label = { Text("抑揚を再生成 (F0 OFF)") },
            )
            FilterChip(
                selected = params.vcPreserveF0,
                onClick = { onChange(params.copy(vcPreserveF0 = true)) },
                label = { Text("元ピッチを維持 (F0 ON)") },
            )
        }
        ParameterSliderRow(
            label = "Seed-VC 拡散ステップ数",
            valueText = "${params.vcSteps} ステップ",
            value = params.vcSteps.toFloat(),
            valueRange = 2f..25f,
            steps = 22,
            onValueChange = { onChange(params.copy(vcSteps = it.roundToInt().coerceIn(2, 25))) },
        )
        CpuThreadsRow(
            cpuThreads = params.cpuThreads,
            onSelect = { onChange(params.copy(cpuThreads = it)) },
        )
    }

    ParameterSliderRow(
        label = "Google音声 話速",
        valueText = "%.2fx".format(params.vcSpeechRate),
        value = params.vcSpeechRate,
        valueRange = 0.7f..1.4f,
        steps = 13,
        onValueChange = {
            val snapped = ((it * 20f).roundToInt() / 20f).coerceIn(0.7f, 1.4f)
            onChange(params.copy(vcSpeechRate = snapped))
        },
    )

    ParameterSliderRow(
        label = "Google音声 ピッチ",
        valueText = "%.2fx".format(params.vcPitch),
        value = params.vcPitch,
        valueRange = 0.8f..1.2f,
        steps = 7,
        onValueChange = {
            val snapped = ((it * 20f).roundToInt() / 20f).coerceIn(0.8f, 1.2f)
            onChange(params.copy(vcPitch = snapped))
        },
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PhononParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    Text("Phonon 言語 & 前処理", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        listOf("ja" to "日本語", "en" to "英語", "fr" to "仏語", "de" to "独語", "es" to "西語").forEach { (lang, label) ->
            FilterChip(
                selected = params.phononLanguage == lang,
                onClick = { onChange(params.copy(phononLanguage = lang)) },
                label = { Text(label) },
            )
        }
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "日本語正規化: ON" else "日本語正規化: OFF") },
        )
    }

    ParameterSliderRow(
        label = "温度 (Temperature)",
        valueText = "%.2f".format(params.phononTemperature),
        value = params.phononTemperature,
        valueRange = 0.2f..1.2f,
        steps = 19,
        onValueChange = {
            val snapped = ((it * 20f).roundToInt() / 20f).coerceIn(0.2f, 1.2f)
            onChange(params.copy(phononTemperature = snapped))
        },
    )

    ParameterSliderRow(
        label = "話速 (速度倍率)",
        valueText = "%.2fx".format(params.phononSpeed),
        value = params.phononSpeed,
        valueRange = 0.7f..1.4f,
        steps = 13,
        onValueChange = {
            val snapped = ((it * 20f).roundToInt() / 20f).coerceIn(0.7f, 1.4f)
            onChange(params.copy(phononSpeed = snapped))
        },
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun NeuTtsParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    Text("NeuTTS Mini 1 言語 (9言語・Open JTalk 1.11内蔵)", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        listOf(
            "ja" to "日本語",
            "en" to "英語(US)",
            "en-GB" to "英語(UK)",
            "zh" to "中国語",
            "ko" to "韓国語",
            "fr" to "仏語",
            "de" to "独語",
            "es" to "西語",
            "pt" to "葡語",
            "it" to "伊語",
        ).forEach { (lang, label) ->
            FilterChip(
                selected = params.neuTtsLanguage == lang,
                onClick = { onChange(params.copy(neuTtsLanguage = lang)) },
                label = { Text(label) },
            )
        }
    }

    Text("推論スレッド & 前処理", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        FilterChip(
            selected = params.neuTtsAutoThreads,
            onClick = { onChange(params.copy(neuTtsAutoThreads = true)) },
            label = { Text("スレッド: 自動最適 (公式推奨)") },
        )
        FilterChip(
            selected = !params.neuTtsAutoThreads,
            onClick = { onChange(params.copy(neuTtsAutoThreads = false)) },
            label = { Text("スレッド: 手動 (${params.cpuThreads}T)") },
        )
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "外部日本語正規化: ON" else "内蔵OpenJTalk正規化 (推奨)") },
        )
    }

    if (!params.neuTtsAutoThreads) {
        CpuThreadsRow(
            cpuThreads = params.cpuThreads,
            onSelect = { onChange(params.copy(cpuThreads = it)) },
        )
    }

    Text("乱数シード (0=ランダム / 固定値で再現比較)", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        listOf(0L to "ランダム (0)", 42L to "固定 42", 1234L to "固定 1234").forEach { (seed, label) ->
            FilterChip(
                selected = params.neuTtsSeed == seed,
                onClick = { onChange(params.copy(neuTtsSeed = seed)) },
                label = { Text(label) },
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Lfm3AudioParamsSection(
    params: EngineLaunchParams,
    installedModelFiles: List<String>,
    onChange: (EngineLaunchParams) -> Unit,
) {
    val installedBaseNames = installedModelFiles
        .map { it.substringAfterLast('/') }
        .toSet()

    Lfm3BenchmarkPresetSelector(
        params = params,
        installedBaseNames = installedBaseNames,
        onChange = onChange,
    )
    HorizontalDivider()

    val backboneFiles = installedModelFiles
        .map { it.substringAfterLast('/') }
        .filter { Lfm3AudioGgufEngine.isBackboneFile(it) }
        .distinct()
        .sorted()
    val mmprojFiles = installedModelFiles
        .map { it.substringAfterLast('/') }
        .filter { Lfm3AudioGgufEngine.isMmprojFile(it) }
        .distinct()
        .sorted()

    if (backboneFiles.isNotEmpty()) {
        Text("バックボーン量子化 (配置済み GGUF)", style = MaterialTheme.typography.labelMedium)
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            FilterChip(
                selected = params.lfm3BackboneFile.isBlank(),
                onClick = { onChange(params.copy(lfm3BackboneFile = "")) },
                label = { Text("自動 (Q4_0優先)") },
            )
            backboneFiles.forEach { fileName ->
                val shortLabel = fileName
                    .removePrefix("LFM3-Audio-2B-")
                    .removeSuffix(".gguf")
                FilterChip(
                    selected = params.lfm3BackboneFile.equals(fileName, ignoreCase = true),
                    onClick = { onChange(params.copy(lfm3BackboneFile = fileName)) },
                    label = { Text(shortLabel) },
                )
            }
        }
    }

    if (mmprojFiles.isNotEmpty()) {
        Text("mmproj / LiquidCodec 量子化", style = MaterialTheme.typography.labelMedium)
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            FilterChip(
                selected = params.lfm3MmprojFile.isBlank(),
                onClick = { onChange(params.copy(lfm3MmprojFile = "")) },
                label = { Text("自動 (Q4_0優先)") },
            )
            mmprojFiles.forEach { fileName ->
                val shortLabel = fileName
                    .removePrefix("mmproj-LFM3-Audio-2B-")
                    .removeSuffix(".gguf")
                FilterChip(
                    selected = params.lfm3MmprojFile.equals(fileName, ignoreCase = true),
                    onClick = { onChange(params.copy(lfm3MmprojFile = fileName)) },
                    label = { Text("mmproj-$shortLabel") },
                )
            }
        }
    }

    Text("既定言語 (18言語・19ロケール対応)", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        listOf(
            "ja" to "日本語",
            "en" to "英語(US)",
            "en-gb" to "英語(UK)",
            "zh" to "中国語",
            "ko" to "韓国語",
            "fr" to "仏語",
            "de" to "独語",
            "es" to "西語",
        ).forEach { (lang, label) ->
            FilterChip(
                selected = params.lfm3Language == lang,
                onClick = { onChange(params.copy(lfm3Language = lang)) },
                label = { Text(label) },
            )
        }
    }

    if (params.backend == EngineBackend.OPENCL) {
        Text("Adreno GPU (OpenCL) オフロード設定", style = MaterialTheme.typography.labelMedium)
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            FilterChip(
                selected = !params.lfm3MmprojUseGpu,
                onClick = { onChange(params.copy(lfm3MmprojUseGpu = false)) },
                label = { Text("mmproj: CPU (安定推奨)") },
            )
            FilterChip(
                selected = params.lfm3MmprojUseGpu,
                onClick = { onChange(params.copy(lfm3MmprojUseGpu = true)) },
                label = { Text("mmproj: GPU (OpenCL)") },
            )
        }
    }

    CpuThreadsRow(
        cpuThreads = params.cpuThreads,
        onSelect = { onChange(params.copy(cpuThreads = it)) },
        options = listOf(4, 5, 6, 8),
    )

    Text("音声サンプリング温度 (公式既定 1.0 / 安定寄り 0.4)", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        listOf(0.4f to "0.4 (安定)", 0.7f to "0.7", 1.0f to "1.0 (公式既定)").forEach { (t, label) ->
            FilterChip(
                selected = kotlin.math.abs(params.lfm3Temperature - t) < 0.05f,
                onClick = { onChange(params.copy(lfm3Temperature = t)) },
                label = { Text(label) },
            )
        }
    }

    Text("乱数シード & 前処理", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        listOf(0L to "ランダム (0)", 42L to "固定 42").forEach { (seed, label) ->
            FilterChip(
                selected = params.lfm3Seed == seed,
                onClick = { onChange(params.copy(lfm3Seed = seed)) },
                label = { Text(label) },
            )
        }
        FilterChip(
            selected = params.lfm3KatakanaEnglish,
            onClick = { onChange(params.copy(lfm3KatakanaEnglish = !params.lfm3KatakanaEnglish)) },
            label = {
                Text(
                    if (params.lfm3KatakanaEnglish) {
                        "英語→カタカナ読み: ON (日本人風)"
                    } else {
                        "英語→カタカナ読み: OFF (ネイティブ風)"
                    },
                )
            },
        )
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "日本語正規化: ON" else "生テキスト入力 (推奨)") },
        )
    }
}

@Composable
private fun Lfm3BenchmarkPresetSelector(
    params: EngineLaunchParams,
    installedBaseNames: Set<String>,
    onChange: (EngineLaunchParams) -> Unit,
) {
    val activePreset = Lfm3BenchmarkPresets.findMatching(params)

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(
            text = "おすすめプリセット（最速 / 音声高品質・各ベスト3）",
            style = MaterialTheme.typography.labelLarge,
        )
        Text(
            text = "※ 表示の秒数 = エンジン入力〜最初の発音までの遅延 (TTFA) / 倍率 = RTF",
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        Lfm3PresetDivisionRow(
            division = Lfm3PresetDivision.FASTEST,
            presets = Lfm3BenchmarkPresets.FASTEST_TOP_3,
            activePresetId = activePreset?.id,
            onSelect = { preset -> onChange(preset.applyTo(params)) },
        )

        Lfm3PresetDivisionRow(
            division = Lfm3PresetDivision.HIGH_QUALITY,
            presets = Lfm3BenchmarkPresets.HIGH_QUALITY_TOP_3,
            activePresetId = activePreset?.id,
            onSelect = { preset -> onChange(preset.applyTo(params)) },
        )

        Text(
            text = if (activePreset != null) {
                "選択中: ${activePreset.shortTitle} — ${activePreset.summary}"
            } else {
                "選択中: カスタム設定（手動調整中）"
            },
            style = MaterialTheme.typography.bodySmall,
            color = if (activePreset != null) {
                MaterialTheme.colorScheme.primary
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
        )

        if (activePreset != null && installedBaseNames.isNotEmpty()) {
            val missingFiles = buildList {
                if (activePreset.lfm3BackboneFile.isNotBlank() &&
                    installedBaseNames.none { it.equals(activePreset.lfm3BackboneFile, ignoreCase = true) }
                ) {
                    add(activePreset.lfm3BackboneFile)
                }
                if (activePreset.lfm3MmprojFile.isNotBlank() &&
                    installedBaseNames.none { it.equals(activePreset.lfm3MmprojFile, ignoreCase = true) }
                ) {
                    add(activePreset.lfm3MmprojFile)
                }
            }
            if (missingFiles.isNotEmpty()) {
                Text(
                    text = "※ ${missingFiles.joinToString(", ")} は未配置のため、配置済み GGUF へ自動フォールバックして動作します。",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun Lfm3PresetDivisionRow(
    division: Lfm3PresetDivision,
    presets: List<Lfm3BenchmarkPreset>,
    activePresetId: String?,
    onSelect: (Lfm3BenchmarkPreset) -> Unit,
) {
    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Text(
            text = "${division.title}（${division.subtitle}）",
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            presets.forEach { preset ->
                val selected = preset.id == activePresetId
                Surface(
                    modifier = Modifier
                        .weight(1f)
                        .clickable { onSelect(preset) },
                    shape = RoundedCornerShape(10.dp),
                    color = if (selected) {
                        MaterialTheme.colorScheme.primaryContainer
                    } else {
                        MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f)
                    },
                    border = BorderStroke(
                        width = if (selected) 1.5.dp else 1.dp,
                        color = if (selected) {
                            MaterialTheme.colorScheme.primary
                        } else {
                            MaterialTheme.colorScheme.outlineVariant
                        },
                    ),
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 7.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        Text(
                            text = preset.shortTitle,
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Bold,
                            color = if (selected) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurface
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = preset.specLine,
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            color = if (selected) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = preset.metricsBadge,
                            style = MaterialTheme.typography.labelSmall,
                            color = if (selected) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PokkaParamsSection(
    params: EngineLaunchParams,
    installedModelFiles: List<String>,
    onChange: (EngineLaunchParams) -> Unit,
) {
    val installedLower = installedModelFiles.map { it.lowercase() }
    Text("Pokka モデルバンドル（Apache-2.0・商用OK）", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        PokkaModelVariant.entries.forEach { variant ->
            val installed = installedLower.any { it.startsWith("${variant.hfSubdir}/model.safetensors") }
            val badge = if (installed) " ✓" else ""
            FilterChip(
                selected = params.pokkaVariantId == variant.id,
                onClick = { onChange(params.copy(pokkaVariantId = variant.id)) },
                label = { Text("${variant.displayName}$badge") },
            )
        }
    }

    Text("既定言語 (Mini: 15言語 / 1.0: 25言語)", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        listOf(
            "ja" to "日本語",
            "en" to "英語",
            "es" to "西語",
            "zh" to "中国語",
            "ko" to "韓国語",
            "fr" to "仏語",
            "de" to "独語",
            "auto" to "自動判別",
        ).forEach { (lang, label) ->
            FilterChip(
                selected = params.pokkaLanguage == lang,
                onClick = { onChange(params.copy(pokkaLanguage = lang)) },
                label = { Text(label) },
            )
        }
    }

    Text("日本語 漢字読み・アクセント G2P (chibi-tts 辞書流用)", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Qwen3JaReadingMode.entries.forEach { mode ->
            FilterChip(
                selected = params.pokkaJaReadingMode == mode,
                onClick = { onChange(params.copy(pokkaJaReadingMode = mode)) },
                label = { Text(mode.label) },
            )
        }
    }

    CpuThreadsRow(
        cpuThreads = params.cpuThreads,
        onSelect = { onChange(params.copy(cpuThreads = it)) },
        options = listOf(2, 4, 6, 8),
    )

    Text("ストリーミング単位 (フレーム数: 1f=80ms / 既定 4f)", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        listOf(2 to "2f (低TTFA)", 4 to "4f (標準推奨)", 8 to "8f (スループット)").forEach { (cf, label) ->
            FilterChip(
                selected = params.pokkaChunkFrames == cf,
                onClick = { onChange(params.copy(pokkaChunkFrames = cf)) },
                label = { Text(label) },
            )
        }
    }

    Text("サンプリング温度 & 前処理", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        listOf(0.25f to "0.25 (安定)", 0.30f to "0.30 (公式既定)", 0.50f to "0.50 (抑揚増)").forEach { (t, label) ->
            FilterChip(
                selected = kotlin.math.abs(params.pokkaTemperature - t) < 0.03f,
                onClick = { onChange(params.copy(pokkaTemperature = t)) },
                label = { Text(label) },
            )
        }
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "日本語正規化: ON" else "日本語正規化: OFF") },
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun LongTailBenchmarkPresetSelector(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    val activePreset = LongTailBenchmarkPresets.findMatching(params)

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(
            text = "実測推奨プリセット（INT4 / INT8 ワンタッチ適用）",
            style = MaterialTheme.typography.labelLarge,
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            LongTailBenchmarkPresets.ALL.forEach { preset ->
                val selected = preset.id == activePreset?.id
                Surface(
                    modifier = Modifier
                        .weight(1f)
                        .clickable { onChange(preset.applyTo(params)) },
                    shape = RoundedCornerShape(10.dp),
                    color = if (selected) {
                        MaterialTheme.colorScheme.primaryContainer
                    } else {
                        MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f)
                    },
                    border = BorderStroke(
                        width = if (selected) 1.5.dp else 1.dp,
                        color = if (selected) {
                            MaterialTheme.colorScheme.primary
                        } else {
                            MaterialTheme.colorScheme.outlineVariant
                        },
                    ),
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 8.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        Text(
                            text = preset.shortTitle,
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Bold,
                            color = if (selected) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurface
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = preset.specLine,
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            color = if (selected) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = preset.metricsBadge,
                            style = MaterialTheme.typography.labelSmall,
                            color = if (selected) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }
        }
        Text(
            text = if (activePreset != null) {
                "選択中: ${activePreset.shortTitle} — ${activePreset.summary}"
            } else {
                "選択中: カスタム設定（手動調整中）"
            },
            style = MaterialTheme.typography.bodySmall,
            color = if (activePreset != null) {
                MaterialTheme.colorScheme.primary
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AutoregressiveLlmParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    if (params.engineId == Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID) {
        LongTailBenchmarkPresetSelector(params = params, onChange = onChange)
    }
    if (params.engineId == Qwen3TtsMnnEngine.ENGINE_ID || params.engineId == Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID) {
        Text("量子化ビット幅 (MNN モデル選択)", style = MaterialTheme.typography.labelMedium)
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            FilterChip(
                selected = params.qwen3QuantBits != 8,
                onClick = { onChange(params.copy(qwen3QuantBits = 4)) },
                label = { Text("4bit (INT4・軽量/高速)") },
            )
            FilterChip(
                selected = params.qwen3QuantBits == 8,
                onClick = { onChange(params.copy(qwen3QuantBits = 8)) },
                label = { Text("8bit (INT8・高精度)") },
            )
        }
        Text("日本語 漢字読み前処理（難読漢字対策）", style = MaterialTheme.typography.labelMedium)
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Qwen3JaReadingMode.entries.forEach { mode ->
                FilterChip(
                    selected = params.qwen3JaReadingMode == mode,
                    onClick = { onChange(params.copy(qwen3JaReadingMode = mode)) },
                    label = { Text(mode.label) },
                )
            }
        }
        Text(
            if (params.engineId == Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID) {
                "※ LongTail-TTS は漢字の原文そのままから難読語・同形異音語を文脈読みする特化モデルのため「OFF (原文そのまま)」を推奨します（Sakana AI Non-Commercial ライセンス / 組み込み話者 ref_audio・リファレンス音声不要）。"
            } else {
                "※ chibi-tts の Google Mecari 辞書 / chibi-yomi を使って漢字をひらがな読みへ変換してから Qwen3-TTS へ渡します（英・西・中など非日本語時は自動スキップ）。"
            },
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }

    val s: SamplingConfig = params.sampling
    ParameterSliderRow(
        label = "温度 (Temperature)",
        valueText = "%.2f".format(s.temperature),
        value = s.temperature,
        valueRange = 0.1f..1.5f,
        steps = 27,
        onValueChange = {
            val snapped = ((it * 20f).roundToInt() / 20f).coerceIn(0.1f, 1.5f)
            onChange(params.copy(sampling = s.copy(temperature = snapped)))
        },
    )

    ParameterSliderRow(
        label = "Top-K (候補数)",
        valueText = "${s.topK}",
        value = s.topK.toFloat(),
        valueRange = 10f..100f,
        steps = 17,
        onValueChange = {
            val snapped = ((it / 5f).roundToInt() * 5).coerceIn(10, 100)
            onChange(params.copy(sampling = s.copy(topK = snapped)))
        },
    )

    ParameterSliderRow(
        label = "Top-P (累積確率)",
        valueText = "%.2f".format(s.topP),
        value = s.topP,
        valueRange = 0.5f..1.0f,
        steps = 9,
        onValueChange = {
            val snapped = ((it * 20f).roundToInt() / 20f).coerceIn(0.5f, 1.0f)
            onChange(params.copy(sampling = s.copy(topP = snapped)))
        },
    )

    ParameterSliderRow(
        label = "繰り返しペナルティ",
        valueText = "%.2f".format(s.repetitionPenalty),
        value = s.repetitionPenalty,
        valueRange = 1.0f..1.5f,
        steps = 9,
        onValueChange = {
            val snapped = ((it * 20f).roundToInt() / 20f).coerceIn(1.0f, 1.5f)
            onChange(params.copy(sampling = s.copy(repetitionPenalty = snapped)))
        },
    )

    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        FilterChip(
            selected = params.useMmap,
            onClick = { onChange(params.copy(useMmap = !params.useMmap)) },
            label = { Text(if (params.useMmap) "メモリマップ読込: ON" else "メモリマップ読込: OFF") },
        )
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "日本語正規化: ON" else "日本語正規化: OFF") },
        )
    }

    CpuThreadsRow(
        cpuThreads = params.cpuThreads,
        onSelect = { onChange(params.copy(cpuThreads = it)) },
        options = listOf(4, 5, 6, 8),
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ChibiParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    Text("読み・アクセント解析フロントエンド", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        ChibiReaderMode.entries.forEach { mode ->
            FilterChip(
                selected = params.chibiReaderMode == mode,
                onClick = { onChange(params.copy(chibiReaderMode = mode)) },
                label = { Text(mode.label) },
            )
        }
    }

    Text("量子化・テキスト正規化", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        FilterChip(
            selected = !params.chibiUseInt8,
            onClick = { onChange(params.copy(chibiUseInt8 = false)) },
            label = { Text("INT4 (軽量・推奨)") },
        )
        FilterChip(
            selected = params.chibiUseInt8,
            onClick = { onChange(params.copy(chibiUseInt8 = true)) },
            label = { Text("INT8 (高精度・要配置)") },
        )
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "前段正規化(日付等): ON" else "前段正規化(日付等): OFF") },
        )
    }

    ParameterSliderRow(
        label = "話速 (Speed)",
        valueText = "%.2fx".format(params.chibiSpeed),
        value = params.chibiSpeed,
        valueRange = 0.5f..1.8f,
        steps = 25,
        onValueChange = {
            val snapped = ((it * 20f).roundToInt() / 20f).coerceIn(0.5f, 1.8f)
            onChange(params.copy(chibiSpeed = snapped))
        },
    )

    Text(
        text = "Android 内蔵 V8 (JavaScriptSandbox) で公式 Wasm を実行します。chibi-yomi と Google Mecari を切り替えて読み・アクセント・速度を比較できます。",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SerifuParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    Text("日本語 読み・ピッチアクセント G2P (chibi-tts 辞書流用 / JMdict フォールバック)", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Qwen3JaReadingMode.entries.forEach { mode ->
            FilterChip(
                selected = params.serifuJaReadingMode == mode,
                onClick = { onChange(params.copy(serifuJaReadingMode = mode)) },
                label = { Text(mode.label) },
            )
        }
    }

    Text("フローマッチング ステップ数 & 前処理", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        listOf(2 to "2st (超高速)", 4 to "4st (公式既定)", 6 to "6st", 8 to "8st").forEach { (st, label) ->
            FilterChip(
                selected = params.serifuSteps == st,
                onClick = { onChange(params.copy(serifuSteps = st)) },
                label = { Text(label) },
            )
        }
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "前段正規化(日付等): ON" else "前段正規化(日付等): OFF") },
        )
    }

    ParameterSliderRow(
        label = "話速 (Speed)",
        valueText = "%.2fx".format(params.serifuSpeed),
        value = params.serifuSpeed,
        valueRange = 0.5f..1.8f,
        steps = 25,
        onValueChange = {
            val snapped = ((it * 20f).roundToInt() / 20f).coerceIn(0.5f, 1.8f)
            onChange(params.copy(serifuSpeed = snapped))
        },
    )

    CpuThreadsRow(
        cpuThreads = params.cpuThreads,
        onSelect = { onChange(params.copy(cpuThreads = it)) },
        options = listOf(2, 4, 6, 8),
    )

    Text(
        text = "明示アクセント記法: [橋|はし|2|が] / [箸|はし|1|が] / [端|はし|0|が]、はし'が、または serifu: h a sh i ] g a . で単語の起伏を指定できます。",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    Text(
        text = "ライセンス: ${SerifuTtsEngine.LICENSE_CREDIT}",
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun BasicEngineParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "日本語正規化: ON" else "日本語正規化: OFF") },
        )
    }
    CpuThreadsRow(
        cpuThreads = params.cpuThreads,
        onSelect = { onChange(params.copy(cpuThreads = it)) },
        options = listOf(4, 5, 6, 8),
    )
}

@Composable
private fun ParameterSliderRow(
    label: String,
    valueText: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    steps: Int,
    onValueChange: (Float) -> Unit,
) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(label, style = MaterialTheme.typography.labelMedium)
            Text(
                text = valueText,
                fontFamily = FontFamily.Monospace,
                style = MaterialTheme.typography.labelMedium,
            )
        }
        Slider(
            value = value.coerceIn(valueRange.start, valueRange.endInclusive),
            onValueChange = onValueChange,
            valueRange = valueRange,
            steps = steps,
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun CpuThreadsRow(
    cpuThreads: Int,
    onSelect: (Int) -> Unit,
    options: List<Int> = listOf(2, 4, 6, 8),
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text("CPU スレッド数", style = MaterialTheme.typography.labelMedium)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            options.forEach { count ->
                FilterChip(
                    selected = cpuThreads == count,
                    onClick = { onSelect(count) },
                    label = { Text("$count") },
                )
            }
        }
    }
}
