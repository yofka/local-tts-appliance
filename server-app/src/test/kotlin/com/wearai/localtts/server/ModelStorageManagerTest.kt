package com.wearai.localtts.server

import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.model.ModelReadiness
import com.wearai.localtts.server.model.ModelStorageManager
import kotlinx.coroutines.runBlocking
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class ModelStorageManagerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun fakeHttpClient(routes: Map<String, ByteArray>): OkHttpClient = OkHttpClient.Builder()
        .addInterceptor { chain ->
            val req = chain.request()
            val path = req.url.encodedPath
            val bodyBytes = routes[path]
            if (bodyBytes != null) {
                Response.Builder()
                    .request(req)
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body(bodyBytes.toResponseBody("application/octet-stream".toMediaType()))
                    .build()
            } else {
                Response.Builder()
                    .request(req)
                    .protocol(Protocol.HTTP_1_1)
                    .code(404)
                    .message("Not Found")
                    .body("Not Found: $path".toResponseBody("text/plain".toMediaType()))
                    .build()
            }
        }
        .build()

    @Test
    fun parsesHuggingFaceRepoIdsAndFormatsSizes() {
        assertEquals("gradium/phonon-40m-ja", ModelStorageManager.parseHuggingFaceRepo("gradium/phonon-40m-ja"))
        assertEquals(
            "Aratako/Irodori-TTS-500M-v5",
            ModelStorageManager.parseHuggingFaceRepo("https://huggingface.co/Aratako/Irodori-TTS-500M-v5"),
        )
        assertNull(ModelStorageManager.parseHuggingFaceRepo("https://example.com/irodori_pack.zip"))
        assertNull(ModelStorageManager.parseHuggingFaceRepo("https://huggingface.co/a/b/resolve/main/model.onnx"))

        assertEquals("512 B", ModelStorageManager.formatByteSize(512L))
        assertEquals("2.0 KB", ModelStorageManager.formatByteSize(2048L))
        assertEquals("1.5 MB", ModelStorageManager.formatByteSize((1.5 * 1024 * 1024).toLong()))
    }

    @Test
    fun downloadsFromMockHuggingFaceApiInspectsFilesAndDeletesIndividuallyAndAll() = runBlocking {
        val ggufPayload = ByteArray(4096) { 0x42 }
        val configPayload = """{"sample_rate":24000}""".toByteArray()
        val treeJson = """
            [
              {"type":"file","path":"README.md","size":100},
              {"type":"file","path":"model.q8.gguf","size":${ggufPayload.size}},
              {"type":"file","path":"config.json","size":${configPayload.size}}
            ]
        """.trimIndent().toByteArray()

        val client = fakeHttpClient(
            mapOf(
                "/api/models/gradium/phonon-40m-ja/tree/main" to treeJson,
                "/gradium/phonon-40m-ja/resolve/main/model.q8.gguf" to ggufPayload,
                "/gradium/phonon-40m-ja/resolve/main/config.json" to configPayload,
            ),
        )

        val modelsRoot = tempFolder.newFolder("models")
        val manager = ModelStorageManager(
            modelsRootDir = modelsRoot,
            okHttpClient = client,
            hfApiBaseUrl = "https://mock.huggingface.local",
        )
        try {
            val initial = manager.state.value.models.first { it.engineId == PhononTtsEngine.ENGINE_ID }
            assertEquals(ModelReadiness.NOT_INSTALLED, initial.readiness)

            val job = manager.startDownload(PhononTtsEngine.ENGINE_ID, "gradium/phonon-40m-ja")
            job.join()

            val after = manager.state.value.models.first { it.engineId == PhononTtsEngine.ENGINE_ID }
            assertEquals(ModelReadiness.READY, after.readiness)
            assertEquals(2, after.files.size)
            assertEquals((ggufPayload.size + configPayload.size).toLong(), after.totalSizeBytes)
            assertTrue(after.files.all { it.lastModifiedMs > 0L })

            // Individual file deletion
            assertTrue(manager.deleteFile(PhononTtsEngine.ENGINE_ID, "config.json"))
            val afterDelOne = manager.state.value.models.first { it.engineId == PhononTtsEngine.ENGINE_ID }
            assertEquals(1, afterDelOne.files.size)
            assertEquals("model.q8.gguf", afterDelOne.files[0].relativePath)

            // Full folder deletion
            assertTrue(manager.deleteAllModelFiles(PhononTtsEngine.ENGINE_ID))
            val afterDelAll = manager.state.value.models.first { it.engineId == PhononTtsEngine.ENGINE_ID }
            assertEquals(ModelReadiness.NOT_INSTALLED, afterDelAll.readiness)
            assertEquals(0L, afterDelAll.totalSizeBytes)
            assertFalse(manager.modelDirFor(PhononTtsEngine.ENGINE_ID).exists())
        } finally {
            manager.release()
        }
    }

    @Test
    fun downloadsAndExtractsZipPackForIrodoriOnnx() = runBlocking {
        val zipBytes = ByteArrayOutputStream().use { baos ->
            ZipOutputStream(baos).use { zos ->
                listOf("text_encoder_int8.onnx", "dit_step_int8.onnx", "distilled_decoder.onnx").forEach { name ->
                    zos.putNextEntry(ZipEntry(name))
                    zos.write(ByteArray(128) { 7 })
                    zos.closeEntry()
                }
            }
            baos.toByteArray()
        }

        val client = fakeHttpClient(mapOf("/irodori_pack.zip" to zipBytes))
        val modelsRoot = tempFolder.newFolder("models_zip")
        val manager = ModelStorageManager(modelsRootDir = modelsRoot, okHttpClient = client)
        try {
            val job = manager.startDownload(
                IrodoriTtsOnnxEngine.ENGINE_ID,
                "https://mock.local/irodori_pack.zip",
            )
            job.join()

            val info = manager.state.value.models.first { it.engineId == IrodoriTtsOnnxEngine.ENGINE_ID }
            assertEquals(ModelReadiness.READY, info.readiness)
            assertEquals(3, info.files.size)
            assertEquals(384L, info.totalSizeBytes)
        } finally {
            manager.release()
        }
    }
}
