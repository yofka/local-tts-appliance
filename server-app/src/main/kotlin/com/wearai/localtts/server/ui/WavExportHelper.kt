package com.wearai.localtts.server.ui

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import com.wearai.localtts.server.client.TtsTestRunRecord
import java.io.File

/**
 * Exports generated TTS WAV clips via Android ShareSheet (`FileProvider`) or
 * saves them into `Downloads/` via `MediaStore.Downloads` (no storage permission needed on API 31+).
 */
object WavExportHelper {

    fun buildExportFileName(record: TtsTestRunRecord): String {
        val safeEngine = record.engineLabel
            .lowercase()
            .replace(Regex("[^a-z0-9]+"), "_")
            .trim('_')
            .take(24)
            .ifEmpty { "tts" }
        return "tts_run${record.runId}_${safeEngine}.wav"
    }

    fun shareWav(context: Context, record: TtsTestRunRecord, wavFile: File): Result<Unit> = runCatching {
        require(wavFile.exists()) { "WAV file not found: ${wavFile.absolutePath}" }
        val authority = "${context.packageName}.fileprovider"
        val uri = FileProvider.getUriForFile(context, authority, wavFile)
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "audio/wav"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "Local TTS #${record.runId} (${record.engineLabel})")
            putExtra(Intent.EXTRA_TEXT, record.text)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(shareIntent, "WAV音声を共有").apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(chooser)
    }

    fun saveWavToDownloads(context: Context, record: TtsTestRunRecord, wavFile: File): Result<String> = runCatching {
        require(wavFile.exists()) { "WAV file not found: ${wavFile.absolutePath}" }
        val displayName = buildExportFileName(record)
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, displayName)
            put(MediaStore.Downloads.MIME_TYPE, "audio/wav")
            put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/LocalTts")
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: error("Failed to create MediaStore entry in Downloads")
        resolver.openOutputStream(uri)?.use { out ->
            wavFile.inputStream().use { input -> input.copyTo(out) }
        } ?: error("Failed to open output stream for $displayName")
        values.clear()
        values.put(MediaStore.Downloads.IS_PENDING, 0)
        resolver.update(uri, values, null, null)
        "Downloads/LocalTts/$displayName"
    }
}
