package com.wearai.localtts.chibi

import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

data class ChibiResolvedModels(
    val ttsFile: File,
    val yomiFile: File?,
    val wordsFile: File?,
    val mecariFile: File?,
)

data class ChibiDownloadAsset(
    val url: String,
    val localName: String,
    val expectedBytes: Long,
)

data class ChibiDownloadProgress(
    val fileName: String,
    val fileIndex: Int,
    val totalFiles: Int,
    val bytesDone: Long,
    val totalBytes: Long,
)

object ChibiModelManager {

    val CORE_YOMI_BUNDLE: List<ChibiDownloadAsset> = listOf(
        ChibiDownloadAsset(
            url = "https://huggingface.co/simulacra-inc/chibi-tts/resolve/f1d97065f3bd87586e2af41aef24e9acc8569c95/chibi-runtime/chibi-tts-int4.gguf",
            localName = "chibi-tts-int4.gguf",
            expectedBytes = 3_100_096L,
        ),
        ChibiDownloadAsset(
            url = "https://huggingface.co/simulacra-inc/chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd/chibi-runtime/chibi-yomi-int4.gguf",
            localName = "chibi-yomi-int4.gguf",
            expectedBytes = 6_764_960L,
        ),
        ChibiDownloadAsset(
            url = "https://huggingface.co/simulacra-inc/chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd/words.tsv",
            localName = "words.tsv",
            expectedBytes = 193_974L,
        ),
    )

    val MECARI_ASSET = ChibiDownloadAsset(
        url = "https://huggingface.co/simulacra-inc/mecari-web/resolve/41b8a8faf84375525da1f8103066c6da9a260897/models/mecari_prons_pitch.bin.xz",
        localName = "mecari_prons_pitch.bin.xz",
        expectedBytes = 25_312_888L,
    )

    fun primaryModelDir(context: Context): File {
        val ext = context.getExternalFilesDir(null)?.let { File(it, "models") }
        val target = ext ?: File(context.filesDir, "models")
        if (!target.exists()) target.mkdirs()
        return target
    }

    fun candidateModelDirs(context: Context): List<File> = buildList {
        context.getExternalFilesDir(null)?.let { add(File(it, "models")) }
        add(File(context.filesDir, "models"))
    }

    /**
     * Lists all readable TTS `.gguf` files (standard `chibi-tts-int4.gguf` plus any custom
     * `chibi-tts add-voice` `.gguf` weights placed in the models directory).
     */
    fun listTtsModelFiles(modelDirs: List<File>): List<File> {
        val seen = LinkedHashMap<String, File>()
        for (dir in modelDirs) {
            if (!dir.isDirectory) continue
            dir.listFiles()
                ?.filter {
                    it.isFile &&
                        it.canRead() &&
                        it.extension.equals("gguf", ignoreCase = true) &&
                        !it.name.contains("yomi", ignoreCase = true)
                }
                ?.sortedBy { it.name.lowercase() }
                ?.forEach { file -> seen.putIfAbsent(file.name, file) }
        }
        return seen.values.toList()
    }

    fun resolveModels(
        modelDirs: List<File>,
        readerMode: ChibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
        preferredTtsFileName: String = "",
    ): ChibiResolvedModels? {
        for (dir in modelDirs) {
            val found = resolveInDir(dir, readerMode, preferredTtsFileName)
            if (found != null) return found
        }
        return null
    }

    fun resolveInDir(
        dir: File,
        readerMode: ChibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
        preferredTtsFileName: String = "",
    ): ChibiResolvedModels? {
        if (!dir.isDirectory) return null
        val files = dir.listFiles()?.filter { it.isFile && it.canRead() }.orEmpty()
        val ttsCandidates = files.filter {
            it.extension.equals("gguf", ignoreCase = true) && !it.name.contains("yomi", ignoreCase = true)
        }
        val preferred = preferredTtsFileName.trim()
        val tts = (if (preferred.isNotEmpty()) ttsCandidates.firstOrNull { it.name.equals(preferred, ignoreCase = true) } else null)
            ?: ttsCandidates.firstOrNull { it.name.equals("chibi-tts-int4.gguf", ignoreCase = true) }
            ?: ttsCandidates.firstOrNull { it.name.equals("chibi-tts-int8.gguf", ignoreCase = true) }
            ?: ttsCandidates.firstOrNull()
            ?: return null

        val yomi = files.firstOrNull { it.name.equals("chibi-yomi-int4.gguf", ignoreCase = true) }
            ?: files.firstOrNull { it.name.equals("chibi-yomi-int8.gguf", ignoreCase = true) }
            ?: files.firstOrNull { it.extension.equals("gguf", ignoreCase = true) && it.name.contains("yomi", ignoreCase = true) }
        val words = files.firstOrNull { it.name.equals("words.tsv", ignoreCase = true) }
        val mecari = files.firstOrNull { it.name.equals("mecari_prons_pitch.bin.xz", ignoreCase = true) }
            ?: files.firstOrNull { it.name.endsWith(".bin.xz", ignoreCase = true) }

        val ready = when (readerMode) {
            ChibiReaderMode.CHIBI_YOMI -> yomi != null
            ChibiReaderMode.MECARI -> mecari != null
        }
        if (!ready) return null

        return ChibiResolvedModels(
            ttsFile = tts,
            yomiFile = yomi,
            wordsFile = words,
            mecariFile = mecari,
        )
    }

    suspend fun downloadAssets(
        targetDir: File,
        assets: List<ChibiDownloadAsset>,
        onProgress: (ChibiDownloadProgress) -> Unit,
    ) = withContext(Dispatchers.IO) {
        targetDir.mkdirs()
        val totalBytes = assets.sumOf { it.expectedBytes }
        var doneSoFar = 0L

        assets.forEachIndexed { idx, asset ->
            if (!currentCoroutineContext().isActive) throw CancellationException("Cancelled")
            val dest = File(targetDir, asset.localName)
            if (dest.isFile && dest.canRead() && asset.expectedBytes > 0L && dest.length() == asset.expectedBytes) {
                doneSoFar += dest.length()
                onProgress(ChibiDownloadProgress(asset.localName, idx + 1, assets.size, doneSoFar, totalBytes))
                return@forEachIndexed
            }

            val part = File(targetDir, "${asset.localName}.part")
            try {
                downloadWithRedirects(asset.url, part) { fileBytes ->
                    onProgress(
                        ChibiDownloadProgress(
                            fileName = asset.localName,
                            fileIndex = idx,
                            totalFiles = assets.size,
                            bytesDone = doneSoFar + fileBytes,
                            totalBytes = totalBytes,
                        ),
                    )
                }
                if (dest.exists()) dest.delete()
                if (!part.renameTo(dest)) {
                    part.copyTo(dest, overwrite = true)
                    part.delete()
                }
                doneSoFar += dest.length()
                onProgress(ChibiDownloadProgress(asset.localName, idx + 1, assets.size, doneSoFar, totalBytes))
            } catch (t: Throwable) {
                part.delete()
                throw t
            }
        }
    }

    private suspend fun downloadWithRedirects(
        initialUrl: String,
        partFile: File,
        onBytes: (Long) -> Unit,
    ) {
        var currentUrl = initialUrl
        var redirects = 0
        while (redirects < 6) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 20_000
                readTimeout = 60_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "ChibiTtsMinimalEngine/0.3")
            }
            try {
                val code = conn.responseCode
                if (code in 300..399) {
                    val loc = conn.getHeaderField("Location")
                        ?: throw IllegalStateException("Redirect $code without Location header")
                    currentUrl = URL(URL(currentUrl), loc).toString()
                    redirects++
                    continue
                }
                if (code !in 200..299) {
                    throw IllegalStateException("HTTP $code downloading $currentUrl")
                }
                var written = 0L
                var lastReport = 0L
                val buf = ByteArray(32 * 1024)
                conn.inputStream.use { input ->
                    FileOutputStream(partFile).use { output ->
                        while (true) {
                            if (!currentCoroutineContext().isActive) throw CancellationException("Cancelled")
                            val n = input.read(buf)
                            if (n <= 0) break
                            output.write(buf, 0, n)
                            written += n
                            val now = System.currentTimeMillis()
                            if (now - lastReport >= 120L) {
                                lastReport = now
                                onBytes(written)
                            }
                        }
                    }
                }
                onBytes(written)
                return
            } finally {
                conn.disconnect()
            }
        }
        throw IllegalStateException("Too many redirects for $initialUrl")
    }
}
