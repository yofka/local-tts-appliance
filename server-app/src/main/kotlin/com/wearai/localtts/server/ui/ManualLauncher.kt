package com.wearai.localtts.server.ui

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.core.content.FileProvider
import com.wearai.localtts.protocol.TtsProtocolConstants
import java.io.File

/**
 * Helper for opening the offline multilingual routing HTML manual:
 *  - Default: launches [ManualViewerActivity] (in-app WebView with instant 100% JS/TOC support
 *    even when the Ktor server is stopped).
 *  - External browser: opens `http://127.0.0.1:<port>/docs/multilingual-routing#<anchor>` in
 *    Chrome / Samsung Internet when the Ktor server is running, or falls back to a cached
 *    FileProvider HTML copy when stopped.
 */
object ManualLauncher {
    const val ASSET_PATH = "manual/multilingual_routing_manual.html"
    const val ASSET_BASE_URI = "file:///android_asset/$ASSET_PATH"
    const val HTTP_MANUAL_PATH = "/docs/multilingual-routing"

    const val ANCHOR_CONCEPT = "sec-concept"
    const val ANCHOR_SIMULATOR = "sec-simulator"
    const val ANCHOR_DETECT = "sec-detect"
    const val ANCHOR_LOAD = "sec-load"
    const val ANCHOR_PRESETS = "sec-presets"
    const val ANCHOR_STEPS = "sec-steps"
    const val ANCHOR_PROTOCOL = "sec-protocol"
    const val ANCHOR_TROUBLE = "sec-trouble"

    fun normalizeAnchor(anchor: String?): String {
        val cleaned = anchor?.trim()?.removePrefix("#").orEmpty()
        return cleaned.takeWhile { it.isLetterOrDigit() || it == '-' || it == '_' }
    }

    fun buildAssetUrl(anchor: String? = null): String {
        val norm = normalizeAnchor(anchor)
        return if (norm.isEmpty()) ASSET_BASE_URI else "$ASSET_BASE_URI#$norm"
    }

    fun buildLocalHttpUrl(
        port: Int = TtsProtocolConstants.DEFAULT_PORT,
        anchor: String? = null,
        host: String = "127.0.0.1",
    ): String {
        val safePort = if (port > 0) port else TtsProtocolConstants.DEFAULT_PORT
        val norm = normalizeAnchor(anchor)
        val base = "http://$host:$safePort$HTTP_MANUAL_PATH"
        return if (norm.isEmpty()) base else "$base#$norm"
    }

    fun openInAppManual(
        context: Context,
        anchor: String? = null,
        serverPort: Int = TtsProtocolConstants.DEFAULT_PORT,
        isServerRunning: Boolean = false,
    ) {
        val intent = Intent(context, ManualViewerActivity::class.java).apply {
            putExtra(ManualViewerActivity.EXTRA_ANCHOR, normalizeAnchor(anchor))
            putExtra(ManualViewerActivity.EXTRA_SERVER_PORT, serverPort)
            putExtra(ManualViewerActivity.EXTRA_SERVER_RUNNING, isServerRunning)
            if (context !is android.app.Activity) {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
        }
        context.startActivity(intent)
    }

    fun openInExternalBrowser(
        context: Context,
        anchor: String? = null,
        serverPort: Int = TtsProtocolConstants.DEFAULT_PORT,
        isServerRunning: Boolean = false,
    ): Result<String> = runCatching {
        if (isServerRunning) {
            val url = buildLocalHttpUrl(port = serverPort, anchor = anchor)
            val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(intent)
            return@runCatching url
        }

        val cacheDir = File(context.cacheDir, "manual_docs").apply { mkdirs() }
        val outFile = File(cacheDir, "multilingual_routing_manual.html")
        context.assets.open(ASSET_PATH).use { input ->
            outFile.outputStream().use { output ->
                input.copyTo(output)
            }
        }
        val authority = "${context.packageName}.fileprovider"
        val uri = FileProvider.getUriForFile(context, authority, outFile)
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "text/html")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
        uri.toString()
    }

    fun readAssetHtml(context: Context): String? = runCatching {
        context.assets.open(ASSET_PATH).bufferedReader(Charsets.UTF_8).use { it.readText() }
    }.getOrNull()
}
