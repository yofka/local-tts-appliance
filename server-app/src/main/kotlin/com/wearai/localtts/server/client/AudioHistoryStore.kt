package com.wearai.localtts.server.client

import com.wearai.localtts.server.service.RunResourceProfile
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File

@Serializable
enum class QualityRating {
    NONE,
    GOOD,
    BAD,
}

@Serializable
private data class PersistedHistoryEntry(
    val runId: Long,
    val wsUrl: String,
    val engineLabel: String,
    val deliveryModeName: String = PlaybackDeliveryMode.STREAMING.name,
    val text: String,
    val playbackStartMs: Long? = null,
    val generationCompleteMs: Long = 0L,
    val firstAudioRxMs: Long? = null,
    val totalAudioMs: Long = 0L,
    val rtf: Double = 0.0,
    val cancelled: Boolean = false,
    val error: String? = null,
    val sampleRate: Int = 24_000,
    val wavFileName: String? = null,
    val waveformPeaks: List<Float> = emptyList(),
    val isFavorite: Boolean = false,
    val qualityRating: QualityRating = QualityRating.NONE,
    val memo: String = "",
    val createdAtMs: Long = 0L,
    val resourceProfile: RunResourceProfile? = null,
)

@Serializable
private data class PersistedHistoryIndex(
    val nextRunId: Long = 1L,
    val entries: List<PersistedHistoryEntry> = emptyList(),
)

/**
 * Persists generated TTS clips (WAV audio + metadata JSON) under app-internal storage
 * (`filesDir/tts_history/`). Retains up to [maxItems] entries while protecting starred
 * favorites (`isFavorite == true`) from automatic eviction.
 */
class AudioHistoryStore(
    private val rootDir: File,
    private val maxItems: Int = DEFAULT_MAX_PERSISTED_ITEMS,
) {
    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
        prettyPrint = true
    }
    private val indexFile: File = File(rootDir, INDEX_FILE_NAME)
    private val lock = Any()

    fun loadAll(): Pair<Long, List<TtsTestRunRecord>> = synchronized(lock) {
        val index = readIndexLocked()
        val records = index.entries.map { entry ->
            val wavFile = entry.wavFileName?.let { File(rootDir, it) }?.takeIf { it.exists() }
            val mode = runCatching { PlaybackDeliveryMode.valueOf(entry.deliveryModeName) }
                .getOrDefault(PlaybackDeliveryMode.STREAMING)
            TtsTestRunRecord(
                runId = entry.runId,
                wsUrl = entry.wsUrl,
                engineLabel = entry.engineLabel,
                deliveryMode = mode,
                text = entry.text,
                playbackStartMs = entry.playbackStartMs,
                generationCompleteMs = entry.generationCompleteMs,
                firstAudioRxMs = entry.firstAudioRxMs,
                totalAudioMs = entry.totalAudioMs,
                rtf = entry.rtf,
                cancelled = entry.cancelled,
                error = entry.error,
                timeline = null,
                resourceProfile = entry.resourceProfile,
                sampleRate = entry.sampleRate,
                recordedPcm = null, // Lazy-loaded from wavFilePath when played
                wavFilePath = wavFile?.absolutePath,
                waveformPeaks = entry.waveformPeaks,
                isFavorite = entry.isFavorite,
                qualityRating = entry.qualityRating,
                memo = entry.memo,
                createdAtMs = entry.createdAtMs,
            )
        }
        val maxExistingId = records.maxOfOrNull { it.runId } ?: 0L
        val nextId = maxOf(index.nextRunId, maxExistingId + 1L)
        nextId to records
    }

    fun saveNewRun(record: TtsTestRunRecord): TtsTestRunRecord = synchronized(lock) {
        if (!rootDir.exists()) rootDir.mkdirs()

        var wavFileName: String? = null
        var wavFilePath: String? = record.wavFilePath
        val pcm = record.recordedPcm
        if (pcm != null && pcm.isNotEmpty()) {
            val fileName = "clip_${record.runId}.wav"
            val wavFile = File(rootDir, fileName)
            val wavBytes = WavCodec.encodePcm16MonoToWav(pcm, record.sampleRate)
            wavFile.writeBytes(wavBytes)
            wavFileName = fileName
            wavFilePath = wavFile.absolutePath
        }

        val peaks = if (record.waveformPeaks.isNotEmpty()) {
            record.waveformPeaks
        } else if (pcm != null && pcm.isNotEmpty()) {
            WavCodec.extractWaveformPeaks(pcm)
        } else {
            emptyList()
        }

        val current = readIndexLocked()
        val newEntry = PersistedHistoryEntry(
            runId = record.runId,
            wsUrl = record.wsUrl,
            engineLabel = record.engineLabel,
            deliveryModeName = record.deliveryMode.name,
            text = record.text,
            playbackStartMs = record.playbackStartMs,
            generationCompleteMs = record.generationCompleteMs,
            firstAudioRxMs = record.firstAudioRxMs,
            totalAudioMs = record.totalAudioMs,
            rtf = record.rtf,
            cancelled = record.cancelled,
            error = record.error,
            sampleRate = record.sampleRate,
            wavFileName = wavFileName,
            waveformPeaks = peaks,
            isFavorite = record.isFavorite,
            qualityRating = record.qualityRating,
            memo = record.memo,
            createdAtMs = record.createdAtMs,
            resourceProfile = record.resourceProfile,
        )

        val merged = (listOf(newEntry) + current.entries.filterNot { it.runId == record.runId }).toMutableList()

        // Evict oldest non-favorite items if over maxItems; favorites are protected
        while (merged.size > maxItems) {
            val victimIdx = merged.indexOfLast { !it.isFavorite }
            if (victimIdx < 0) break // All items are favorites; keep them
            val victim = merged.removeAt(victimIdx)
            victim.wavFileName?.let { File(rootDir, it).delete() }
        }

        val nextRunId = maxOf(current.nextRunId, record.runId + 1L)
        writeIndexLocked(PersistedHistoryIndex(nextRunId = nextRunId, entries = merged))

        record.copy(
            wavFilePath = wavFilePath,
            waveformPeaks = peaks,
        )
    }

    fun updateAnnotations(
        runId: Long,
        isFavorite: Boolean? = null,
        qualityRating: QualityRating? = null,
        memo: String? = null,
    ) = synchronized(lock) {
        val current = readIndexLocked()
        val updated = current.entries.map { entry ->
            if (entry.runId == runId) {
                entry.copy(
                    isFavorite = isFavorite ?: entry.isFavorite,
                    qualityRating = qualityRating ?: entry.qualityRating,
                    memo = memo ?: entry.memo,
                )
            } else {
                entry
            }
        }
        writeIndexLocked(current.copy(entries = updated))
    }

    fun deleteRun(runId: Long) = synchronized(lock) {
        val current = readIndexLocked()
        val target = current.entries.firstOrNull { it.runId == runId }
        target?.wavFileName?.let { File(rootDir, it).delete() }
        val remaining = current.entries.filterNot { it.runId == runId }
        writeIndexLocked(current.copy(entries = remaining))
    }

    fun clearAll(keepFavorites: Boolean = false) = synchronized(lock) {
        val current = readIndexLocked()
        val (kept, removed) = if (keepFavorites) {
            current.entries.partition { it.isFavorite }
        } else {
            emptyList<PersistedHistoryEntry>() to current.entries
        }
        removed.forEach { it.wavFileName?.let { fn -> File(rootDir, fn).delete() } }
        writeIndexLocked(current.copy(entries = kept))
    }

    fun loadPcmForRun(record: TtsTestRunRecord): Pair<ByteArray, Int>? {
        val inMem = record.recordedPcm
        if (inMem != null && inMem.isNotEmpty()) {
            return inMem to record.sampleRate
        }
        val path = record.wavFilePath ?: return null
        val file = File(path)
        if (!file.exists()) return null
        return runCatching { WavCodec.decodeWavToPcm16Mono(file.readBytes()) }.getOrNull()
    }

    fun ensureWavFile(record: TtsTestRunRecord): File? = synchronized(lock) {
        record.wavFilePath?.let { File(it) }?.takeIf { it.exists() }?.let { return it }
        val pcm = record.recordedPcm?.takeIf { it.isNotEmpty() } ?: return null
        if (!rootDir.exists()) rootDir.mkdirs()
        val file = File(rootDir, "clip_${record.runId}.wav")
        file.writeBytes(WavCodec.encodePcm16MonoToWav(pcm, record.sampleRate))
        file
    }

    private fun readIndexLocked(): PersistedHistoryIndex {
        if (!indexFile.exists()) return PersistedHistoryIndex()
        return runCatching {
            json.decodeFromString<PersistedHistoryIndex>(indexFile.readText())
        }.getOrDefault(PersistedHistoryIndex())
    }

    private fun writeIndexLocked(index: PersistedHistoryIndex) {
        if (!rootDir.exists()) rootDir.mkdirs()
        val tmp = File(rootDir, "$INDEX_FILE_NAME.tmp")
        tmp.writeText(json.encodeToString(index))
        if (!tmp.renameTo(indexFile)) {
            indexFile.writeText(tmp.readText())
            tmp.delete()
        }
    }

    companion object {
        const val DEFAULT_MAX_PERSISTED_ITEMS = 50
        private const val INDEX_FILE_NAME = "history.json"
    }
}
