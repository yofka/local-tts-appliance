package com.wearai.localtts.server.client

import com.wearai.localtts.client.ClientSegmentMetrics
import kotlin.math.abs

/**
 * Pipeline stages plotted on the staircase Gantt timeline.
 */
enum class TimelineStage(
    val shortLabel: String,
    val displayLabel: String,
    val colorArgb: Long,
) {
    PREFILL("Prefill", "Prefill (前処理)", 0xFF7C4DFFL),
    GENERATE("生成", "生成 (TTS推論)", 0xFF2979FFL),
    STREAM_SEND("音声送信", "ストリーム音声送信", 0xFFFF9100L),
    PACKET_RX("パケット受信", "パケット受信 (Client RX)", 0xFF00BFA5L),
    PLAYBACK("再生", "再生 (AudioTrack)", 0xFF00C853L),
}

/**
 * Client-side per-chunk PCM receive timestamp relative to request send (`t0 = 0 ms`).
 */
data class ClientRxChunk(
    val index: Int,
    val rxMs: Long,
    val audioMs: Long,
)

/**
 * One horizontal lane (row) in the staircase Gantt chart.
 */
data class TimelineRow(
    val rowIndex: Int,
    val label: String,
)

/**
 * A timed stage bar plotted in a specific [rowIndex] from [startMs] to [endMs].
 */
data class TimelineSpan(
    val id: String,
    val rowIndex: Int,
    val rowLabel: String,
    val stage: TimelineStage,
    val startMs: Long,
    val endMs: Long,
    val detail: String = "",
) {
    val durationMs: Long get() = (endMs - startMs).coerceAtLeast(0L)
}

/**
 * A named instant on the timeline that can be selected as Marker A or Marker B
 * for arbitrary 2-point time-lag measurement.
 */
data class TimelinePoint(
    val id: String,
    val label: String,
    val timeMs: Long,
    val stage: TimelineStage? = null,
    val rowIndex: Int? = null,
)

/**
 * Complete per-run timeline trace across Prefill -> Generate -> Stream Send -> Packet RX -> Playback.
 */
data class TtsTimelineTrace(
    val totalDurationMs: Long,
    val generationCompleteMs: Long,
    val playbackStartMs: Long?,
    val rows: List<TimelineRow>,
    val spans: List<TimelineSpan>,
    val points: List<TimelinePoint>,
) {
    fun deltaMs(a: TimelinePoint, b: TimelinePoint): Long = abs(b.timeMs - a.timeMs)

    fun signedDeltaMs(a: TimelinePoint, b: TimelinePoint): Long = b.timeMs - a.timeMs

    fun findPoint(id: String): TimelinePoint? = points.firstOrNull { it.id == id }

    /**
     * Finds the closest recorded [TimelinePoint] to a tapped `(timeMs, rowIndex)` coordinate.
     * Prefers points on [rowIndex] if one exists within a reasonable window.
     */
    fun nearestPoint(timeMs: Long, rowIndex: Int? = null): TimelinePoint? {
        if (points.isEmpty()) return null
        if (rowIndex != null) {
            val onRow = points.filter { it.rowIndex == rowIndex }
            val bestOnRow = onRow.minByOrNull { abs(it.timeMs - timeMs) }
            if (bestOnRow != null) return bestOnRow
        }
        return points.minByOrNull { abs(it.timeMs - timeMs) }
    }
}

object TimelineTraceBuilder {
    const val POINT_REQ_SENT = "req_sent"
    const val POINT_PREFILL_START = "prefill_start"
    const val POINT_PREFILL_END = "prefill_end"
    const val POINT_CHUNK0_GEN_START = "c0_gen_start"
    const val POINT_CHUNK0_GEN_END = "c0_gen_end"
    const val POINT_CHUNK0_SEND_END = "c0_send_end"
    const val POINT_CHUNK0_RX = "c0_rx"
    const val POINT_PLAYBACK_START = "playback_start"
    const val POINT_GEN_COMPLETE = "gen_complete"

    fun build(
        segments: List<ClientSegmentMetrics>,
        rxChunks: List<ClientRxChunk>,
        playbackStartMs: Long?,
        generationCompleteMs: Long,
    ): TtsTimelineTrace {
        val sortedSegments = segments.sortedBy { it.segIndex }
        val rows = mutableListOf<TimelineRow>()
        val spans = mutableListOf<TimelineSpan>()
        val points = mutableListOf<TimelinePoint>()

        points.add(
            TimelinePoint(
                id = POINT_REQ_SENT,
                label = "要求送信 (t=0)",
                timeMs = 0L,
                stage = null,
                rowIndex = null,
            ),
        )

        var nextRowIndex = 0
        var rxCursor = 0
        var globalChunkIndex = 0
        var playCursorMs: Long? = playbackStartMs
        var prevSegEndMs = 0L
        var maxEndMs = generationCompleteMs.coerceAtLeast(1L)
        val multiSegment = sortedSegments.size > 1

        if (sortedSegments.isNotEmpty()) {
            sortedSegments.forEachIndexed { segPos, seg ->
                val metrics = seg.serverMetrics
                val chunkTimings = metrics.chunkTimings
                val firstRxForSeg = rxChunks.getOrNull(rxCursor)
                val firstServerChunk = chunkTimings.firstOrNull()

                // Project server segment-relative timestamps onto client t0 = 0 ms axis,
                // splitting round-trip delta between request upload and PCM packet transit
                val segBaseMs = if (segPos == 0) {
                    val estOffset = if (firstRxForSeg != null && firstServerChunk != null) {
                        ((firstRxForSeg.rxMs - firstServerChunk.sendEndMs) / 2L).coerceIn(0L, 15L)
                    } else {
                        0L
                    }
                    estOffset
                } else {
                    val anchoredByRx = if (firstRxForSeg != null && firstServerChunk != null) {
                        (firstRxForSeg.rxMs - firstServerChunk.sendEndMs).coerceAtLeast(0L)
                    } else {
                        prevSegEndMs
                    }
                    maxOf(prevSegEndMs, anchoredByRx)
                }

                // 1) Prefill row
                val prefillRowIndex = nextRowIndex++
                val prefillLabel = if (multiSegment) "Seg${seg.segIndex} Prefill" else "Prefill"
                rows.add(TimelineRow(prefillRowIndex, prefillLabel))

                val prefillStart = segBaseMs + metrics.prefillStartMs
                val prefillEnd = (segBaseMs + metrics.prefillEndMs).coerceAtLeast(prefillStart)
                spans.add(
                    TimelineSpan(
                        id = "seg${seg.segIndex}_prefill",
                        rowIndex = prefillRowIndex,
                        rowLabel = prefillLabel,
                        stage = TimelineStage.PREFILL,
                        startMs = prefillStart,
                        endMs = prefillEnd,
                        detail = "${prefillEnd - prefillStart} ms",
                    ),
                )
                if (segPos == 0) {
                    points.add(
                        TimelinePoint(
                            id = POINT_PREFILL_START,
                            label = "Prefill 開始",
                            timeMs = prefillStart,
                            stage = TimelineStage.PREFILL,
                            rowIndex = prefillRowIndex,
                        ),
                    )
                    points.add(
                        TimelinePoint(
                            id = POINT_PREFILL_END,
                            label = "Prefill 完了",
                            timeMs = prefillEnd,
                            stage = TimelineStage.PREFILL,
                            rowIndex = prefillRowIndex,
                        ),
                    )
                } else {
                    points.add(
                        TimelinePoint(
                            id = "seg${seg.segIndex}_prefill_end",
                            label = "$prefillLabel 完了",
                            timeMs = prefillEnd,
                            stage = TimelineStage.PREFILL,
                            rowIndex = prefillRowIndex,
                        ),
                    )
                }
                maxEndMs = maxOf(maxEndMs, prefillEnd)

                // 2) Per-chunk rows: Generate -> Stream Send -> Packet RX -> Playback
                chunkTimings.forEach { ct ->
                    val chunkIdx = globalChunkIndex++
                    val rx = rxChunks.getOrNull(rxCursor++)
                    val rowIdx = nextRowIndex++
                    val rowLabel = if (multiSegment) "S${seg.segIndex}#${ct.seqNo}" else "Chunk #${ct.seqNo}"
                    rows.add(TimelineRow(rowIdx, rowLabel))

                    val genStart = segBaseMs + ct.genStartMs
                    val genEnd = (segBaseMs + ct.genEndMs).coerceAtLeast(genStart)
                    val sendStart = (segBaseMs + ct.sendStartMs).coerceAtLeast(genEnd)
                    val sendEnd = (segBaseMs + ct.sendEndMs).coerceAtLeast(sendStart)

                    spans.add(
                        TimelineSpan(
                            id = "c${chunkIdx}_gen",
                            rowIndex = rowIdx,
                            rowLabel = rowLabel,
                            stage = TimelineStage.GENERATE,
                            startMs = genStart,
                            endMs = genEnd,
                            detail = "${genEnd - genStart} ms",
                        ),
                    )
                    spans.add(
                        TimelineSpan(
                            id = "c${chunkIdx}_send",
                            rowIndex = rowIdx,
                            rowLabel = rowLabel,
                            stage = TimelineStage.STREAM_SEND,
                            startMs = sendStart,
                            endMs = sendEnd,
                            detail = "${sendEnd - sendStart} ms",
                        ),
                    )

                    val rxEnd = if (rx != null) maxOf(rx.rxMs, sendEnd) else sendEnd
                    val rxStart = sendEnd.coerceAtMost(rxEnd)
                    spans.add(
                        TimelineSpan(
                            id = "c${chunkIdx}_rx",
                            rowIndex = rowIdx,
                            rowLabel = rowLabel,
                            stage = TimelineStage.PACKET_RX,
                            startMs = rxStart,
                            endMs = rxEnd,
                            detail = "RX @${rxEnd}ms",
                        ),
                    )

                    points.add(
                        TimelinePoint(
                            id = if (chunkIdx == 0) POINT_CHUNK0_GEN_START else "c${chunkIdx}_gen_start",
                            label = "$rowLabel 生成開始",
                            timeMs = genStart,
                            stage = TimelineStage.GENERATE,
                            rowIndex = rowIdx,
                        ),
                    )
                    points.add(
                        TimelinePoint(
                            id = if (chunkIdx == 0) POINT_CHUNK0_GEN_END else "c${chunkIdx}_gen_end",
                            label = "$rowLabel 生成完了",
                            timeMs = genEnd,
                            stage = TimelineStage.GENERATE,
                            rowIndex = rowIdx,
                        ),
                    )
                    points.add(
                        TimelinePoint(
                            id = if (chunkIdx == 0) POINT_CHUNK0_SEND_END else "c${chunkIdx}_send_end",
                            label = "$rowLabel 音声送信完了",
                            timeMs = sendEnd,
                            stage = TimelineStage.STREAM_SEND,
                            rowIndex = rowIdx,
                        ),
                    )
                    points.add(
                        TimelinePoint(
                            id = if (chunkIdx == 0) POINT_CHUNK0_RX else "c${chunkIdx}_rx",
                            label = "$rowLabel パケット受信",
                            timeMs = rxEnd,
                            stage = TimelineStage.PACKET_RX,
                            rowIndex = rowIdx,
                        ),
                    )

                    val audioMs = maxOf(ct.audioMs, rx?.audioMs ?: 0L)
                    if (playCursorMs != null && audioMs > 0L) {
                        val pStart = maxOf(playCursorMs!!, rxEnd)
                        val pEnd = pStart + audioMs
                        playCursorMs = pEnd
                        spans.add(
                            TimelineSpan(
                                id = "c${chunkIdx}_play",
                                rowIndex = rowIdx,
                                rowLabel = rowLabel,
                                stage = TimelineStage.PLAYBACK,
                                startMs = pStart,
                                endMs = pEnd,
                                detail = "${audioMs} ms audio",
                            ),
                        )
                        if (chunkIdx == 0) {
                            points.add(
                                TimelinePoint(
                                    id = POINT_PLAYBACK_START,
                                    label = "再生開始 ($rowLabel)",
                                    timeMs = pStart,
                                    stage = TimelineStage.PLAYBACK,
                                    rowIndex = rowIdx,
                                ),
                            )
                        } else {
                            points.add(
                                TimelinePoint(
                                    id = "c${chunkIdx}_play_start",
                                    label = "$rowLabel 再生開始",
                                    timeMs = pStart,
                                    stage = TimelineStage.PLAYBACK,
                                    rowIndex = rowIdx,
                                ),
                            )
                        }
                        maxEndMs = maxOf(maxEndMs, pEnd)
                    }
                    maxEndMs = maxOf(maxEndMs, rxEnd)
                }

                prevSegEndMs = maxOf(prevSegEndMs, segBaseMs + metrics.totalGenMs)
            }
        } else if (rxChunks.isNotEmpty()) {
            // Fallback when server did not attach per-chunk metrics (e.g. cancelled mid-flight or older server)
            rxChunks.forEachIndexed { idx, rx ->
                val rowIdx = nextRowIndex++
                val rowLabel = "Chunk #$idx"
                rows.add(TimelineRow(rowIdx, rowLabel))
                val rxStart = if (idx == 0) 0L else rxChunks[idx - 1].rxMs
                val rxEnd = maxOf(rx.rxMs, rxStart)
                spans.add(
                    TimelineSpan(
                        id = "c${idx}_rx",
                        rowIndex = rowIdx,
                        rowLabel = rowLabel,
                        stage = TimelineStage.PACKET_RX,
                        startMs = rxStart,
                        endMs = rxEnd,
                        detail = "RX @${rxEnd}ms",
                    ),
                )
                points.add(
                    TimelinePoint(
                        id = if (idx == 0) POINT_CHUNK0_RX else "c${idx}_rx",
                        label = "$rowLabel パケット受信",
                        timeMs = rxEnd,
                        stage = TimelineStage.PACKET_RX,
                        rowIndex = rowIdx,
                    ),
                )
                if (playCursorMs != null && rx.audioMs > 0L) {
                    val pStart = maxOf(playCursorMs!!, rxEnd)
                    val pEnd = pStart + rx.audioMs
                    playCursorMs = pEnd
                    spans.add(
                        TimelineSpan(
                            id = "c${idx}_play",
                            rowIndex = rowIdx,
                            rowLabel = rowLabel,
                            stage = TimelineStage.PLAYBACK,
                            startMs = pStart,
                            endMs = pEnd,
                            detail = "${rx.audioMs} ms audio",
                        ),
                    )
                    if (idx == 0) {
                        points.add(
                            TimelinePoint(
                                id = POINT_PLAYBACK_START,
                                label = "再生開始 ($rowLabel)",
                                timeMs = pStart,
                                stage = TimelineStage.PLAYBACK,
                                rowIndex = rowIdx,
                            ),
                        )
                    }
                    maxEndMs = maxOf(maxEndMs, pEnd)
                }
                maxEndMs = maxOf(maxEndMs, rxEnd)
            }
        }

        if (playbackStartMs != null && points.none { it.id == POINT_PLAYBACK_START }) {
            points.add(
                TimelinePoint(
                    id = POINT_PLAYBACK_START,
                    label = "再生開始",
                    timeMs = playbackStartMs,
                    stage = TimelineStage.PLAYBACK,
                    rowIndex = null,
                ),
            )
            maxEndMs = maxOf(maxEndMs, playbackStartMs)
        }

        points.add(
            TimelinePoint(
                id = POINT_GEN_COMPLETE,
                label = "生成完了 (全チャンク受信)",
                timeMs = generationCompleteMs,
                stage = null,
                rowIndex = null,
            ),
        )

        val sortedPoints = points.sortedWith(compareBy<TimelinePoint> { it.timeMs }.thenBy { it.rowIndex ?: -1 })
        return TtsTimelineTrace(
            totalDurationMs = maxOf(maxEndMs, generationCompleteMs).coerceAtLeast(1L),
            generationCompleteMs = generationCompleteMs,
            playbackStartMs = playbackStartMs,
            rows = rows,
            spans = spans,
            points = sortedPoints,
        )
    }
}
