package com.wearai.localtts.server

import com.wearai.localtts.server.client.AudioHistoryStore
import com.wearai.localtts.server.client.PlaybackDeliveryMode
import com.wearai.localtts.server.client.QualityRating
import com.wearai.localtts.server.client.TtsTestRunRecord
import com.wearai.localtts.server.client.WavCodec
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sin

class WavCodecAndHistoryStoreTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun makeSinePcm(sampleRate: Int, durationMs: Int): ByteArray {
        val samples = (sampleRate * durationMs) / 1000
        val bytes = ByteArray(samples * 2)
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until samples) {
            val s = (sin(2.0 * Math.PI * 440.0 * i / sampleRate) * 16000.0).toInt().toShort()
            buf.putShort(s)
        }
        return bytes
    }

    @Test
    fun wavEncodeDecodeRoundTripAndWaveformPeaks() {
        val pcm = makeSinePcm(sampleRate = 24_000, durationMs = 200)
        val wav = WavCodec.encodePcm16MonoToWav(pcm, sampleRate = 24_000)
        assertEquals(44 + pcm.size, wav.size)

        val (decodedPcm, decodedSr) = WavCodec.decodeWavToPcm16Mono(wav)
        assertEquals(24_000, decodedSr)
        assertArrayEquals(pcm, decodedPcm)

        val peaks = WavCodec.extractWaveformPeaks(pcm, bucketCount = 32)
        assertEquals(32, peaks.size)
        assertTrue(peaks.all { it in 0.05f..1.0f })
        assertTrue(peaks.max() >= 0.9f)
    }

    @Test
    fun historyStorePersistsAcrossRestartAndProtectsFavoritesOnEviction() {
        val dir = tempFolder.newFolder("tts_history")
        val store = AudioHistoryStore(rootDir = dir, maxItems = 3)
        val pcm = makeSinePcm(sampleRate = 24_000, durationMs = 100)

        fun dummyRecord(id: Long, text: String, fav: Boolean = false) = TtsTestRunRecord(
            runId = id,
            wsUrl = "ws://127.0.0.1:8765/v1/tts/stream",
            engineLabel = "irodori-tts-onnx",
            deliveryMode = PlaybackDeliveryMode.STREAMING,
            text = text,
            playbackStartMs = 80L,
            generationCompleteMs = 150L,
            firstAudioRxMs = 70L,
            totalAudioMs = 100L,
            rtf = 1.5,
            sampleRate = 24_000,
            recordedPcm = pcm,
            isFavorite = fav,
        )

        val r1 = store.saveNewRun(dummyRecord(1L, "お気に入りの原稿", fav = true))
        assertNotNull(r1.wavFilePath)
        assertTrue(File(r1.wavFilePath!!).exists())
        assertEquals(WavCodec.DEFAULT_WAVEFORM_BUCKETS, r1.waveformPeaks.size)

        store.saveNewRun(dummyRecord(2L, "通常2"))
        store.saveNewRun(dummyRecord(3L, "通常3"))
        store.updateAnnotations(runId = 3L, qualityRating = QualityRating.GOOD, memo = "自然な抑揚")

        // Saving #4 exceeds maxItems=3: oldest non-favorite (#2) should be evicted, while #1 (favorite) stays!
        store.saveNewRun(dummyRecord(4L, "通常4"))

        // Simulate app restart with a brand new AudioHistoryStore instance
        val reloadedStore = AudioHistoryStore(rootDir = dir, maxItems = 3)
        val (nextId, loaded) = reloadedStore.loadAll()
        assertEquals(5L, nextId)
        assertEquals(listOf(4L, 3L, 1L), loaded.map { it.runId })
        assertTrue(loaded.first { it.runId == 1L }.isFavorite)
        assertEquals(QualityRating.GOOD, loaded.first { it.runId == 3L }.qualityRating)
        assertEquals("自然な抑揚", loaded.first { it.runId == 3L }.memo)
        assertFalse("evicted clip_2.wav should be deleted", File(dir, "clip_2.wav").exists())

        // Verify lazy PCM load from WAV file works after restart
        val loadedPcmPair = reloadedStore.loadPcmForRun(loaded.first { it.runId == 1L })
        assertNotNull(loadedPcmPair)
        assertArrayEquals(pcm, loadedPcmPair!!.first)

        // Verify clearAll(keepFavorites = true) retains only starred clips
        reloadedStore.clearAll(keepFavorites = true)
        val (_, afterClear) = reloadedStore.loadAll()
        assertEquals(listOf(1L), afterClear.map { it.runId })
    }
}
