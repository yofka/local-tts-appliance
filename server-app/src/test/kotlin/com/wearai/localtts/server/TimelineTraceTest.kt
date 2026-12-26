package com.wearai.localtts.server

import com.wearai.localtts.client.ClientSegmentMetrics
import com.wearai.localtts.protocol.ChunkTimingRecord
import com.wearai.localtts.protocol.SynthesisMetrics
import com.wearai.localtts.server.client.ClientRxChunk
import com.wearai.localtts.server.client.TimelineStage
import com.wearai.localtts.server.client.TimelineTraceBuilder
import com.wearai.localtts.server.ui.chooseTickStepMs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TimelineTraceTest {

    @Test
    fun buildsStaircaseFiveStageTraceAndMeasuresArbitraryTwoPointLag() {
        val segMetrics = ClientSegmentMetrics(
            uttId = "utt-1",
            segIndex = 0,
            endToEndTtfaMs = 95L,
            serverMetrics = SynthesisMetrics(
                totalAudioMs = 160L,
                ttfaMs = 90L,
                totalGenMs = 150L,
                rtf = 0.9375,
                chunkCount = 2,
                prefillStartMs = 0L,
                prefillEndMs = 60L,
                chunkTimings = listOf(
                    ChunkTimingRecord(
                        seqNo = 0,
                        genStartMs = 60L,
                        genEndMs = 88L,
                        sendStartMs = 88L,
                        sendEndMs = 90L,
                        audioMs = 80L,
                    ),
                    ChunkTimingRecord(
                        seqNo = 1,
                        genStartMs = 90L,
                        genEndMs = 145L,
                        sendStartMs = 145L,
                        sendEndMs = 148L,
                        audioMs = 80L,
                    ),
                ),
            ),
        )
        val rxChunks = listOf(
            ClientRxChunk(index = 0, rxMs = 95L, audioMs = 80L),
            ClientRxChunk(index = 1, rxMs = 154L, audioMs = 80L),
        )

        val trace = TimelineTraceBuilder.build(
            segments = listOf(segMetrics),
            rxChunks = rxChunks,
            playbackStartMs = 105L,
            generationCompleteMs = 160L,
        )

        // Rows: Prefill, Chunk #0, Chunk #1
        assertEquals(listOf("Prefill", "Chunk #0", "Chunk #1"), trace.rows.map { it.label })
        assertEquals(TimelineStage.entries.toSet(), trace.spans.map { it.stage }.toSet())

        // Verify staircase playback spans: Chunk #0 plays [105..185], Chunk #1 plays [185..265]
        val play0 = trace.spans.first { it.id == "c0_play" }
        val play1 = trace.spans.first { it.id == "c1_play" }
        assertEquals(105L, play0.startMs)
        assertEquals(185L, play0.endMs)
        assertEquals(185L, play1.startMs)
        assertEquals(265L, play1.endMs)
        assertEquals(265L, trace.totalDurationMs)

        // Verify arbitrary 2-point lag measurements
        val prefillEnd = trace.findPoint(TimelineTraceBuilder.POINT_PREFILL_END)!!
        val chunk0Rx = trace.findPoint(TimelineTraceBuilder.POINT_CHUNK0_RX)!!
        val playStart = trace.findPoint(TimelineTraceBuilder.POINT_PLAYBACK_START)!!

        // segBaseMs = (95 - 90) / 2 = 2 -> prefillEnd = 62, chunk0SendEnd = 92, chunk0Rx = 95 -> delta = 33 ms
        assertEquals(33L, trace.deltaMs(prefillEnd, chunk0Rx))
        assertEquals(33L, trace.signedDeltaMs(prefillEnd, chunk0Rx))
        assertEquals(-33L, trace.signedDeltaMs(chunk0Rx, prefillEnd))
        assertEquals(10L, trace.deltaMs(chunk0Rx, playStart))

        // Verify nearestPoint prefers tapped row
        val nearest = trace.nearestPoint(timeMs = 95L, rowIndex = 1)
        assertNotNull(nearest)
        assertEquals(TimelineTraceBuilder.POINT_CHUNK0_RX, nearest!!.id)
    }

    @Test
    fun fallsBackGracefullyWhenServerChunkTimingsAreAbsent() {
        val rxChunks = listOf(
            ClientRxChunk(index = 0, rxMs = 40L, audioMs = 60L),
            ClientRxChunk(index = 1, rxMs = 80L, audioMs = 60L),
        )
        val trace = TimelineTraceBuilder.build(
            segments = emptyList(),
            rxChunks = rxChunks,
            playbackStartMs = 50L,
            generationCompleteMs = 90L,
        )
        assertEquals(2, trace.rows.size)
        assertTrue(trace.spans.any { it.stage == TimelineStage.PACKET_RX })
        assertTrue(trace.spans.any { it.stage == TimelineStage.PLAYBACK })
        assertNotNull(trace.findPoint(TimelineTraceBuilder.POINT_PLAYBACK_START))
        assertEquals(170L, trace.totalDurationMs)
    }

    @Test
    fun chooseTickStepAdaptsToDurationAndZoom() {
        assertEquals(50L, chooseTickStepMs(totalMs = 200L, zoomFactor = 1f))
        assertEquals(20L, chooseTickStepMs(totalMs = 200L, zoomFactor = 2f))
        assertEquals(250L, chooseTickStepMs(totalMs = 1200L, zoomFactor = 1f))
    }
}
