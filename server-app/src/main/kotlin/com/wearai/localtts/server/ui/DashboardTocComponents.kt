package com.wearai.localtts.server.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

enum class DashboardSectionId(
    val numberLabel: String,
    val title: String,
    val shortLabel: String,
    val isSubSection: Boolean = false,
) {
    SYSTEM_TTS("1", "システムTTS設定", "システムTTS"),
    ENGINE_SWITCH("2", "TTSエンジン・モデル切替", "エンジン"),
    MULTILINGUAL_ROUTING("2.1", "多言語ルーティング", "多言語", isSubSection = true),
    LOOPBACK_TEST("3", "アプリ内 TTS生成・再生テスト", "テスト"),
    NETWORK_ENDPOINTS("4", "USB / Wi-Fi 接続先一覧", "接続先"),
    DEVICE_STATUS("5", "端末状態・直近の合成結果", "端末状態"),
    SELF_TEST("6", "端末設定・セルフテスト", "セルフテスト"),
}

/**
 * Pure-Kotlin scroll-spy helper that determines which [DashboardSectionId] is currently active
 * for the given [scrollY] position and recorded card Y offsets.
 */
internal fun resolveActiveDashboardSection(
    scrollY: Int,
    sectionOffsets: Map<DashboardSectionId, Int>,
    thresholdPx: Int = 80,
): DashboardSectionId {
    val ordered = DashboardSectionId.entries
    val available = ordered.filter { sectionOffsets.containsKey(it) }
    if (available.isEmpty()) return DashboardSectionId.SYSTEM_TTS

    val probe = scrollY.coerceAtLeast(0) + thresholdPx.coerceAtLeast(0)
    var active = available.first()
    for (section in available) {
        val y = sectionOffsets[section] ?: continue
        if (y <= probe) {
            active = section
        } else {
            break
        }
    }
    return active
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DashboardTocBottomSheet(
    activeSection: DashboardSectionId,
    onSelectSection: (DashboardSectionId) -> Unit,
    onOpenManual: () -> Unit,
    onDismiss: () -> Unit,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 4.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                text = "メイン画面 目次（タップでジャンプ）",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
            Text(
                text = "現在表示中のカードをハイライト表示しています",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))

            DashboardSectionId.entries.forEach { section ->
                val isCurrent = section == activeSection
                Surface(
                    shape = RoundedCornerShape(10.dp),
                    color = if (isCurrent) {
                        MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.7f)
                    } else {
                        MaterialTheme.colorScheme.surface
                    },
                    border = if (isCurrent) {
                        BorderStroke(1.dp, MaterialTheme.colorScheme.primary)
                    } else {
                        null
                    },
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { onSelectSection(section) },
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(
                                start = if (section.isSubSection) 28.dp else 12.dp,
                                end = 12.dp,
                                top = if (section.isSubSection) 8.dp else 11.dp,
                                bottom = if (section.isSubSection) 8.dp else 11.dp,
                            ),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Surface(
                            shape = CircleShape,
                            color = if (isCurrent) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.outlineVariant
                            },
                            modifier = Modifier.size(8.dp),
                        ) {}
                        Text(
                            text = if (section.isSubSection) "↳ ${section.title}" else "${section.numberLabel}. ${section.title}",
                            style = if (section.isSubSection) {
                                MaterialTheme.typography.bodyMedium
                            } else {
                                MaterialTheme.typography.bodyLarge
                            },
                            fontWeight = if (isCurrent) FontWeight.Bold else FontWeight.Medium,
                            color = if (isCurrent) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurface
                            },
                            modifier = Modifier.weight(1f),
                        )
                        if (isCurrent) {
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = MaterialTheme.colorScheme.primary,
                            ) {
                                Text(
                                    text = "今ここ",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onPrimary,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                                )
                            }
                        }
                    }
                }
            }

            HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
            OutlinedButton(
                onClick = {
                    onDismiss()
                    onOpenManual()
                },
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("? 多言語ルーティング マニュアルを開く")
            }
            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

@Composable
fun FloatingDashboardTocPill(
    activeSection: DashboardSectionId,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Surface(
        shape = RoundedCornerShape(999.dp),
        color = MaterialTheme.colorScheme.primary,
        shadowElevation = 6.dp,
        modifier = modifier.clickable(onClick = onClick),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 9.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                text = "☰ 目次",
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.onPrimary,
            )
            Surface(
                shape = RoundedCornerShape(999.dp),
                color = MaterialTheme.colorScheme.onPrimary.copy(alpha = 0.20f),
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Text(
                        text = activeSection.shortLabel,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onPrimary,
                        modifier = Modifier.padding(horizontal = 7.dp, vertical = 1.dp),
                    )
                }
            }
        }
    }
}
