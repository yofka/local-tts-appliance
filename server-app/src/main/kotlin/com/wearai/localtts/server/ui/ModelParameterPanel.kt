package com.wearai.localtts.server.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriModelVariant
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.SamplingConfig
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
                        EngineLaunchParams(
                            engineId = params.engineId,
                            backend = params.backend,
                        ),
                    )
                },
            ) {
                Text("デフォルトに戻す")
            }
        }

        when (params.engineId) {
            IrodoriTtsOnnxEngine.ENGINE_ID -> IrodoriParamsSection(params, onChange)
            GoogleTtsSeedVcEngine.ENGINE_ID -> GoogleSeedVcParamsSection(params, onChange)
            PhononTtsEngine.ENGINE_ID -> PhononParamsSection(params, onChange)
            "qwen3-tts-mnn", "zonos3-mini-ggml", "cosyvoice3-mnn" -> AutoregressiveLlmParamsSection(params, onChange)
            else -> BasicEngineParamsSection(params, onChange)
        }

        Text(
            text = "Active Tag: ${params.compactTag()}",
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
    Text("Irodori Model Variant", style = MaterialTheme.typography.labelMedium)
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

    Text("Decoder & Streaming", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        FilterChip(
            selected = params.preferDistilledDecoder,
            onClick = { onChange(params.copy(preferDistilledDecoder = true)) },
            label = { Text("Distilled 24k (DeNA)") },
        )
        FilterChip(
            selected = !params.preferDistilledDecoder,
            onClick = { onChange(params.copy(preferDistilledDecoder = false)) },
            label = { Text("Original 48k") },
        )
        FilterChip(
            selected = params.streamingDecodeEnabled,
            onClick = { onChange(params.copy(streamingDecodeEnabled = !params.streamingDecodeEnabled)) },
            label = { Text(if (params.streamingDecodeEnabled) "Stream Decode: ON" else "Stream Decode: OFF") },
        )
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "日本語正規化: ON" else "日本語正規化: OFF") },
        )
    }

    ParameterSliderRow(
        label = "DiT Diffusion Steps",
        valueText = "${params.irodoriSteps} steps",
        value = params.irodoriSteps.toFloat(),
        valueRange = 1f..20f,
        steps = 18,
        onValueChange = { onChange(params.copy(irodoriSteps = it.roundToInt().coerceIn(1, 20))) },
    )

    ParameterSliderRow(
        label = "CFG Guidance Scale",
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
            label = "Stream Decode Window",
            valueText = "${params.irodoriStreamChunkFrames} frames (~${"%.1f".format(params.irodoriStreamChunkFrames / 25f)}s)",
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
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun GoogleSeedVcParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    Text("Google TTS + Seed-VC Filter", style = MaterialTheme.typography.labelMedium)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        FilterChip(
            selected = params.vcFilterEnabled,
            onClick = { onChange(params.copy(vcFilterEnabled = true)) },
            label = { Text("Seed-VC ON") },
        )
        FilterChip(
            selected = !params.vcFilterEnabled,
            onClick = { onChange(params.copy(vcFilterEnabled = false)) },
            label = { Text("Passthrough (Raw TTS)") },
        )
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "日本語正規化: ON" else "日本語正規化: OFF") },
        )
    }

    if (params.vcFilterEnabled) {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            FilterChip(
                selected = !params.vcPreserveF0,
                onClick = { onChange(params.copy(vcPreserveF0 = false)) },
                label = { Text("Prosody Regen (F0 OFF)") },
            )
            FilterChip(
                selected = params.vcPreserveF0,
                onClick = { onChange(params.copy(vcPreserveF0 = true)) },
                label = { Text("Keep F0 (F0 ON)") },
            )
        }
        ParameterSliderRow(
            label = "Seed-VC Diffusion Steps",
            valueText = "${params.vcSteps} steps",
            value = params.vcSteps.toFloat(),
            valueRange = 4f..25f,
            steps = 20,
            onValueChange = { onChange(params.copy(vcSteps = it.roundToInt().coerceIn(4, 25))) },
        )
    }

    ParameterSliderRow(
        label = "Google TTS 話速 (Rate)",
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
        label = "Google TTS ピッチ (Pitch)",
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
        listOf("ja", "en", "fr", "de", "es").forEach { lang ->
            FilterChip(
                selected = params.phononLanguage == lang,
                onClick = { onChange(params.copy(phononLanguage = lang)) },
                label = { Text(lang.uppercase()) },
            )
        }
        FilterChip(
            selected = params.enableJapaneseNormalization,
            onClick = { onChange(params.copy(enableJapaneseNormalization = !params.enableJapaneseNormalization)) },
            label = { Text(if (params.enableJapaneseNormalization) "日本語正規化: ON" else "日本語正規化: OFF") },
        )
    }

    ParameterSliderRow(
        label = "Temperature",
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
        label = "話速 (Speed)",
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
private fun AutoregressiveLlmParamsSection(
    params: EngineLaunchParams,
    onChange: (EngineLaunchParams) -> Unit,
) {
    val s: SamplingConfig = params.sampling
    ParameterSliderRow(
        label = "Temperature",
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
        label = "Top-K",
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
        label = "Top-P",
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
        label = "Repetition Penalty",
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
            label = { Text(if (params.useMmap) "mmap: ON" else "mmap: OFF") },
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
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text("CPU Threads", style = MaterialTheme.typography.labelMedium)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf(2, 4, 6, 8).forEach { count ->
                FilterChip(
                    selected = cpuThreads == count,
                    onClick = { onSelect(count) },
                    label = { Text("$count") },
                )
            }
        }
    }
}
