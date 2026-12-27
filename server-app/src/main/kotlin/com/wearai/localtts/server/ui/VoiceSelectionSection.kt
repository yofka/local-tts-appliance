package com.wearai.localtts.server.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.EngineVoiceOption
import com.wearai.localtts.server.voice.VoiceCatalogUiState
import java.util.Locale

private const val LANG_FILTER_ALL = "__all__"

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun VoiceSelectionSection(
    params: EngineLaunchParams,
    voiceState: VoiceCatalogUiState,
    onSelectVoice: (engineId: String, option: EngineVoiceOption) -> Unit,
    onUpdateIrodoriCustomCaption: (String) -> Unit,
    onSelectSeedVcRefVoice: (String) -> Unit,
    onDownloadAllJaPhononVoices: () -> Unit,
    onFetchFullPhononCatalog: () -> Unit,
    onImportReferenceWav: () -> Unit,
    onRefreshVoices: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val engineId = params.engineId
    val voices = voiceState.voicesFor(engineId)
    val selectedVoiceId = voiceState.selectedVoiceIdFor(engineId)
    val selectedOption = voiceState.selectedVoiceOptionFor(engineId)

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
                text = "声・話者選択 (${voices.size}件)",
                style = MaterialTheme.typography.labelLarge,
            )
            TextButton(onClick = onRefreshVoices) {
                Text("一覧更新")
            }
        }

        if (selectedOption != null) {
            Text(
                text = buildString {
                    append("選択中: ")
                    append(selectedOption.displayName)
                    if (selectedOption.description.isNotBlank()) {
                        append(" — ")
                        append(selectedOption.description)
                    }
                },
                style = MaterialTheme.typography.bodySmall,
                fontWeight = FontWeight.Medium,
            )
        }

        if (voiceState.isLoadingCatalog || voiceState.downloadingVoiceId != null) {
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
        }

        if (voiceState.statusNotice.isNotBlank()) {
            Text(
                text = voiceState.statusNotice,
                style = MaterialTheme.typography.bodySmall,
                color = if (voiceState.statusNotice.startsWith("エラー")) {
                    MaterialTheme.colorScheme.error
                } else {
                    MaterialTheme.colorScheme.primary
                },
            )
        }

        when (engineId) {
            GoogleTtsSeedVcEngine.ENGINE_ID -> GoogleTtsSeedVcVoicePicker(
                params = params,
                voices = voices,
                selectedVoiceId = selectedVoiceId,
                referenceWavs = voiceState.referenceWavVoices,
                selectedSeedVcRefId = voiceState.seedVcReferenceVoiceId,
                onSelectGuideVoice = { onSelectVoice(engineId, it) },
                onSelectSeedVcRefVoice = onSelectSeedVcRefVoice,
                onImportReferenceWav = onImportReferenceWav,
            )

            PhononTtsEngine.ENGINE_ID -> PhononVoicePicker(
                voices = voices,
                selectedVoiceId = selectedVoiceId,
                downloadingVoiceId = voiceState.downloadingVoiceId,
                isLoadingCatalog = voiceState.isLoadingCatalog,
                phononCatalogCount = voiceState.phononCatalogCount,
                onSelectVoice = { onSelectVoice(engineId, it) },
                onDownloadAllJa = onDownloadAllJaPhononVoices,
                onFetchFullCatalog = onFetchFullPhononCatalog,
            )

            IrodoriTtsOnnxEngine.ENGINE_ID -> IrodoriVoicePicker(
                voices = voices,
                selectedVoiceId = selectedVoiceId,
                customCaption = voiceState.irodoriCustomCaption,
                onSelectVoice = { onSelectVoice(engineId, it) },
                onUpdateCustomCaption = onUpdateIrodoriCustomCaption,
            )

            NeuTtsMiniEngine.ENGINE_ID,
            ChibiTtsEngine.ENGINE_ID,
            SerifuTtsEngine.ENGINE_ID,
            "mock-pcm",
            -> SimpleVoiceChipGrid(
                voices = voices,
                selectedVoiceId = selectedVoiceId,
                onSelect = { onSelectVoice(engineId, it) },
            )

            PokkaTtsEngine.ENGINE_ID -> ReferenceAndSpeakerVoicePicker(
                engineId = engineId,
                voices = voices,
                selectedVoiceId = selectedVoiceId,
                onSelectVoice = { onSelectVoice(engineId, it) },
                onImportReferenceWav = onImportReferenceWav,
            )

            Lfm3AudioGgufEngine.ENGINE_ID -> ScrollableVoiceChipGrid(
                voices = voices,
                selectedVoiceId = selectedVoiceId,
                onSelect = { onSelectVoice(engineId, it) },
            )

            else -> ReferenceAndSpeakerVoicePicker(
                engineId = engineId,
                voices = voices,
                selectedVoiceId = selectedVoiceId,
                onSelectVoice = { onSelectVoice(engineId, it) },
                onImportReferenceWav = onImportReferenceWav,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun GoogleTtsSeedVcVoicePicker(
    params: EngineLaunchParams,
    voices: List<EngineVoiceOption>,
    selectedVoiceId: String,
    referenceWavs: List<EngineVoiceOption>,
    selectedSeedVcRefId: String,
    onSelectGuideVoice: (EngineVoiceOption) -> Unit,
    onSelectSeedVcRefVoice: (String) -> Unit,
    onImportReferenceWav: () -> Unit,
) {
    val languageGroups = remember(voices) {
        voices
            .filter { it.id != EngineVoiceCatalog.AUTO_VOICE_ID }
            .groupBy { it.language.lowercase(Locale.ROOT).ifBlank { "other" } }
            .entries
            .sortedWith(
                compareBy<Map.Entry<String, List<EngineVoiceOption>>>(
                    { it.key != "ja" },
                    { it.key != "en" },
                    { -it.value.size },
                    { it.key },
                ),
            )
    }
    var selectedLangFilter by remember { mutableStateOf("ja") }

    Text("Google / OS 音声 (${voices.size}種)", style = MaterialTheme.typography.labelMedium)
    if (languageGroups.size > 1) {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            languageGroups.take(6).forEach { (lang, list) ->
                FilterChip(
                    selected = selectedLangFilter == lang,
                    onClick = { selectedLangFilter = lang },
                    label = { Text("${languageDisplayName(lang)} (${list.size})") },
                )
            }
            FilterChip(
                selected = selectedLangFilter == LANG_FILTER_ALL,
                onClick = { selectedLangFilter = LANG_FILTER_ALL },
                label = { Text("全言語 (${voices.size})") },
            )
        }
    }

    val filteredVoices = remember(voices, selectedLangFilter) {
        if (selectedLangFilter == LANG_FILTER_ALL) {
            voices
        } else {
            voices.filter {
                it.id == EngineVoiceCatalog.AUTO_VOICE_ID ||
                    it.language.equals(selectedLangFilter, ignoreCase = true)
            }
        }
    }

    ScrollableVoiceChipGrid(
        voices = filteredVoices,
        selectedVoiceId = selectedVoiceId,
        onSelect = onSelectGuideVoice,
    )

    if (params.vcFilterEnabled) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "Seed-VC ターゲット話者（参照WAV: ${referenceWavs.size}件）",
                style = MaterialTheme.typography.labelMedium,
            )
            TextButton(onClick = onImportReferenceWav) {
                Text("参照WAVを追加")
            }
        }
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            FilterChip(
                selected = selectedSeedVcRefId.isBlank(),
                onClick = { onSelectSeedVcRefVoice(EngineVoiceCatalog.SEED_VC_SELF_REF_ID) },
                label = { Text("元音声維持（参照なし）") },
            )
            referenceWavs.forEach { wav ->
                FilterChip(
                    selected = selectedSeedVcRefId == wav.id,
                    onClick = { onSelectSeedVcRefVoice(wav.id) },
                    label = { Text(wav.displayName) },
                )
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PhononVoicePicker(
    voices: List<EngineVoiceOption>,
    selectedVoiceId: String,
    downloadingVoiceId: String?,
    isLoadingCatalog: Boolean,
    phononCatalogCount: Int,
    onSelectVoice: (EngineVoiceOption) -> Unit,
    onDownloadAllJa: () -> Unit,
    onFetchFullCatalog: () -> Unit,
) {
    val jaVoices = remember(voices) {
        voices.filter { it.id == EngineVoiceCatalog.PHONON_DEFAULT_VOICE_ID || it.language == "ja" }
    }
    val missingJaCount = remember(jaVoices) {
        jaVoices.count { it.id != EngineVoiceCatalog.PHONON_DEFAULT_VOICE_ID && !it.isInstalled }
    }
    val languageGroups = remember(voices) {
        voices
            .filter { it.id != EngineVoiceCatalog.PHONON_DEFAULT_VOICE_ID }
            .groupBy { it.language.lowercase(Locale.ROOT).ifBlank { "other" } }
            .entries
            .sortedWith(
                compareBy<Map.Entry<String, List<EngineVoiceOption>>>(
                    { it.key != "ja" },
                    { it.key != "en" },
                    { -it.value.size },
                    { it.key },
                ),
            )
    }

    var selectedLangFilter by remember { mutableStateOf("ja") }

    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        if (missingJaCount > 0) {
            OutlinedButton(
                onClick = onDownloadAllJa,
                enabled = !isLoadingCatalog && downloadingVoiceId == null,
            ) {
                Text("日本語ボイス全6種を取得 (約1.5MB)")
            }
        }
        if (phononCatalogCount < 50) {
            OutlinedButton(
                onClick = onFetchFullCatalog,
                enabled = !isLoadingCatalog && downloadingVoiceId == null,
            ) {
                Text("公式全165ボイス一覧を取得")
            }
        }
    }

    if (languageGroups.size > 1) {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            languageGroups.forEach { (lang, list) ->
                FilterChip(
                    selected = selectedLangFilter == lang,
                    onClick = { selectedLangFilter = lang },
                    label = { Text("${languageDisplayName(lang)} (${list.size})") },
                )
            }
            FilterChip(
                selected = selectedLangFilter == LANG_FILTER_ALL,
                onClick = { selectedLangFilter = LANG_FILTER_ALL },
                label = { Text("全言語 (${voices.size})") },
            )
        }
    }

    val filteredVoices = remember(voices, selectedLangFilter) {
        if (selectedLangFilter == LANG_FILTER_ALL) {
            voices
        } else {
            voices.filter {
                it.id == EngineVoiceCatalog.PHONON_DEFAULT_VOICE_ID ||
                    it.language.equals(selectedLangFilter, ignoreCase = true)
            }
        }
    }

    ScrollableVoiceChipGrid(
        voices = filteredVoices,
        selectedVoiceId = selectedVoiceId,
        downloadingVoiceId = downloadingVoiceId,
        onSelect = onSelectVoice,
    )
    Text(
        text = "※ ↓ 付きボイスはタップで自動取得 (各256KB) して即時適用されます（サーバー再起動不要）",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun IrodoriVoicePicker(
    voices: List<EngineVoiceOption>,
    selectedVoiceId: String,
    customCaption: String,
    onSelectVoice: (EngineVoiceOption) -> Unit,
    onUpdateCustomCaption: (String) -> Unit,
) {
    SimpleVoiceChipGrid(
        voices = voices,
        selectedVoiceId = selectedVoiceId,
        onSelect = onSelectVoice,
    )

    val activeCaption = remember(selectedVoiceId, customCaption) {
        EngineVoiceCatalog.resolveIrodoriCaption(selectedVoiceId, customCaption)
    }
    if (selectedVoiceId == EngineVoiceCatalog.IRODORI_CUSTOM_VOICE_ID) {
        OutlinedTextField(
            value = customCaption,
            onValueChange = onUpdateCustomCaption,
            label = { Text("声質プロンプト（日本語/英語で声の特徴を指定）") },
            placeholder = { Text("例: 落ち着いた大人の女性の声。優しくクリアに話す。") },
            minLines = 2,
            maxLines = 3,
            modifier = Modifier.fillMaxWidth(),
        )
    } else if (!activeCaption.isNullOrBlank()) {
        Text(
            text = "適用プロンプト: $activeCaption",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ReferenceAndSpeakerVoicePicker(
    engineId: String,
    voices: List<EngineVoiceOption>,
    selectedVoiceId: String,
    onSelectVoice: (EngineVoiceOption) -> Unit,
    onImportReferenceWav: () -> Unit,
) {
    if (voices.isEmpty()) {
        Text(
            text = "$engineId 用の話者/参照WAVがまだありません。WAVファイルを追加してください。",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    } else {
        ScrollableVoiceChipGrid(
            voices = voices,
            selectedVoiceId = selectedVoiceId,
            onSelect = onSelectVoice,
        )
    }
    OutlinedButton(onClick = onImportReferenceWav) {
        Text("参照WAVファイルを追加")
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SimpleVoiceChipGrid(
    voices: List<EngineVoiceOption>,
    selectedVoiceId: String,
    onSelect: (EngineVoiceOption) -> Unit,
) {
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        voices.forEach { option ->
            FilterChip(
                selected = option.id == selectedVoiceId,
                onClick = { onSelect(option) },
                label = { Text(option.displayName) },
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ScrollableVoiceChipGrid(
    voices: List<EngineVoiceOption>,
    selectedVoiceId: String,
    downloadingVoiceId: String? = null,
    onSelect: (EngineVoiceOption) -> Unit,
) {
    val content: @Composable () -> Unit = {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            voices.forEach { option ->
                val isDownloading = downloadingVoiceId == option.id
                val chipLabel = when {
                    isDownloading -> "${option.displayName} (取得中...)"
                    !option.isInstalled -> "${option.displayName} ↓"
                    else -> option.displayName
                }
                FilterChip(
                    selected = option.id == selectedVoiceId,
                    enabled = !isDownloading,
                    onClick = { onSelect(option) },
                    label = { Text(chipLabel) },
                )
            }
        }
    }
    if (voices.size > 14) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 220.dp)
                .verticalScroll(rememberScrollState()),
        ) {
            content()
        }
    } else {
        content()
    }
}

private fun languageDisplayName(code: String): String = when (code.lowercase(Locale.ROOT)) {
    "ja" -> "日本語"
    "en" -> "英語"
    "zh" -> "中国語"
    "ko" -> "韓国語"
    "fr" -> "仏語"
    "de" -> "独語"
    "es" -> "西語"
    "pt" -> "葡語"
    "it" -> "伊語"
    "ar" -> "アラビア語"
    "hi" -> "ヒンディー語"
    "sv" -> "スウェーデン語"
    "pl" -> "ポーランド語"
    "nl" -> "オランダ語"
    "fi" -> "フィンランド語"
    "no" -> "ノルウェー語"
    else -> code.uppercase(Locale.ROOT)
}
