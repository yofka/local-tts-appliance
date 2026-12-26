package com.wearai.localtts.server

import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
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
            "Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8",
            ModelStorageManager.parseHuggingFaceRepo("https://huggingface.co/Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8"),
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

    @Test
    fun filtersRedundantIrodoriOnnxFilesAndSkipsCompletedFilesOnRetry() = runBlocking {
        val textPayload = ByteArray(128) { 1 }
        val ditPayload = ByteArray(256) { 2 }
        val dacvaePayload = ByteArray(512) { 3 }
        val tokPayload = """{"version":"1.0"}""".toByteArray()
        val treeJson = """
            [
              {"type":"file","path":"LICENSES/MIT.txt","size":100},
              {"type":"file","path":"text_encoder_int8.onnx","size":${textPayload.size}},
              {"type":"file","path":"dit_step_int8.onnx","size":${ditPayload.size}},
              {"type":"file","path":"dacvae_decode.onnx","size":${dacvaePayload.size}},
              {"type":"file","path":"dacvae_decode_int8.onnx","size":999},
              {"type":"file","path":"dacvae_decode_qnn_fp16_f64.onnx","size":999},
              {"type":"file","path":"voice_decoder_a.bin","size":999},
              {"type":"file","path":"tokenizer/tokenizer.json","size":${tokPayload.size}}
            ]
        """.trimIndent().toByteArray()

        var downloadHits = 0
        val routes = mapOf(
            "/api/models/Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8/tree/main" to treeJson,
            "/Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8/resolve/main/text_encoder_int8.onnx" to textPayload,
            "/Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8/resolve/main/dit_step_int8.onnx" to ditPayload,
            "/Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8/resolve/main/dacvae_decode.onnx" to dacvaePayload,
            "/Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8/resolve/main/tokenizer/tokenizer.json" to tokPayload,
        )
        val client = OkHttpClient.Builder()
            .addInterceptor { chain ->
                val req = chain.request()
                val path = req.url.encodedPath
                if (path.contains("/resolve/")) downloadHits++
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

        val modelsRoot = tempFolder.newFolder("models_irodori")
        val manager = ModelStorageManager(
            modelsRootDir = modelsRoot,
            okHttpClient = client,
            hfApiBaseUrl = "https://mock.huggingface.local",
        )
        try {
            val defaultSpec = ModelStorageManager.CATALOG.first { it.engineId == IrodoriTtsOnnxEngine.ENGINE_ID }
            assertEquals("Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8", defaultSpec.defaultSourceUrl)

            manager.startDownload(IrodoriTtsOnnxEngine.ENGINE_ID, defaultSpec.defaultSourceUrl).join()
            val info = manager.state.value.models.first { it.engineId == IrodoriTtsOnnxEngine.ENGINE_ID }
            assertEquals(ModelReadiness.READY, info.readiness)
            assertEquals(
                listOf("dacvae_decode.onnx", "dit_step_int8.onnx", "text_encoder_int8.onnx", "tokenizer/tokenizer.json"),
                info.files.map { it.relativePath },
            )
            assertEquals(4, downloadHits)

            // Re-running skips already-completed files of matching size
            manager.startDownload(IrodoriTtsOnnxEngine.ENGINE_ID, defaultSpec.defaultSourceUrl).join()
            assertEquals(4, downloadHits)
        } finally {
            manager.release()
        }
    }

    @Test
    fun persistsAndRestoresHfTokenAndSendsBearerHeaderOnDownload() = runBlocking {
        var persistedToken = ""
        val ggufPayload = ByteArray(1024) { 0x11 }
        val treeJson = """[{"type":"file","path":"model.q8.gguf","size":${ggufPayload.size}}]""".toByteArray()
        val seenAuthHeaders = mutableListOf<String?>()

        val client = OkHttpClient.Builder()
            .addInterceptor { chain ->
                val req = chain.request()
                val auth = req.header("Authorization")
                seenAuthHeaders += auth
                val path = req.url.encodedPath
                if (path == "/api/models/gradium/phonon-40m-ja/tree/main") {
                    Response.Builder()
                        .request(req).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                        .body(treeJson.toResponseBody("application/json".toMediaType()))
                        .build()
                } else if (path == "/gradium/phonon-40m-ja/resolve/main/model.q8.gguf") {
                    if (auth == "Bearer hf_test_secret_123") {
                        Response.Builder()
                            .request(req).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                            .body(ggufPayload.toResponseBody("application/octet-stream".toMediaType()))
                            .build()
                    } else {
                        Response.Builder()
                            .request(req).protocol(Protocol.HTTP_1_1).code(401).message("Unauthorized")
                            .body("Unauthorized".toResponseBody("text/plain".toMediaType()))
                            .build()
                    }
                } else {
                    Response.Builder()
                        .request(req).protocol(Protocol.HTTP_1_1).code(404).message("Not Found")
                        .body("Not Found".toResponseBody("text/plain".toMediaType()))
                        .build()
                }
            }
            .build()

        val modelsRoot = tempFolder.newFolder("models_token")
        val firstManager = ModelStorageManager(
            modelsRootDir = modelsRoot,
            okHttpClient = client,
            hfApiBaseUrl = "https://mock.huggingface.local",
            loadPersistedHfToken = { persistedToken },
            persistHfToken = { persistedToken = it },
        )
        try {
            firstManager.updateHfToken("  hf_test_secret_123  ")
            assertEquals("hf_test_secret_123", persistedToken)
            assertEquals("hf_test_secret_123", firstManager.state.value.savedHfToken)
        } finally {
            firstManager.release()
        }

        // Simulate app restart with a fresh ModelStorageManager instance
        val restoredManager = ModelStorageManager(
            modelsRootDir = modelsRoot,
            okHttpClient = client,
            hfApiBaseUrl = "https://mock.huggingface.local",
            loadPersistedHfToken = { persistedToken },
            persistHfToken = { persistedToken = it },
        )
        try {
            assertEquals("hf_test_secret_123", restoredManager.state.value.savedHfToken)
            // Even when hfToken arg is omitted, persisted token is sent automatically
            restoredManager.startDownload(PhononTtsEngine.ENGINE_ID, "gradium/phonon-40m-ja").join()
            val info = restoredManager.state.value.models.first { it.engineId == PhononTtsEngine.ENGINE_ID }
            assertEquals(ModelReadiness.READY, info.readiness)
            assertTrue(seenAuthHeaders.isNotEmpty() && seenAuthHeaders.all { it == "Bearer hf_test_secret_123" })

            restoredManager.updateHfToken("")
            assertEquals("", persistedToken)
            assertEquals("", restoredManager.state.value.savedHfToken)
        } finally {
            restoredManager.release()
        }
    }

    @Test
    fun downloadsSeedVcV2Int8OnnxPackAndSkipsFp16Subfolder() = runBlocking {
        val dummyOnnx = ByteArray(256) { 0x33 }
        val dummyNpy = ByteArray(128) { 0x44 }
        val treeJson = """
            [
              {"type":"file","path":"README.md","size":1000},
              {"type":"file","path":"fp16/content.onnx","size":9999},
              {"type":"file","path":"fp16/campplus.onnx","size":9999},
              {"type":"file","path":"fp16/regulator.onnx","size":9999},
              {"type":"file","path":"fp16/estimator.onnx","size":9999},
              {"type":"file","path":"fp16/vocoder.onnx","size":9999},
              {"type":"file","path":"fp16/mel_basis.npy","size":9999},
              {"type":"file","path":"int8/pipeline.py","size":9000},
              {"type":"file","path":"int8/content.onnx","size":${dummyOnnx.size}},
              {"type":"file","path":"int8/campplus.onnx","size":${dummyOnnx.size}},
              {"type":"file","path":"int8/regulator.onnx","size":${dummyOnnx.size}},
              {"type":"file","path":"int8/estimator.onnx","size":${dummyOnnx.size}},
              {"type":"file","path":"int8/vocoder.onnx","size":${dummyOnnx.size}},
              {"type":"file","path":"int8/mel_basis.npy","size":${dummyNpy.size}}
            ]
        """.trimIndent().toByteArray()

        val client = fakeHttpClient(
            mapOf(
                "/api/models/moonbox-dev/Seed-VC-v2-ONNX/tree/main" to treeJson,
                "/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/int8/content.onnx" to dummyOnnx,
                "/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/int8/campplus.onnx" to dummyOnnx,
                "/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/int8/regulator.onnx" to dummyOnnx,
                "/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/int8/estimator.onnx" to dummyOnnx,
                "/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/int8/vocoder.onnx" to dummyOnnx,
                "/moonbox-dev/Seed-VC-v2-ONNX/resolve/main/int8/mel_basis.npy" to dummyNpy,
            ),
        )

        val modelsRoot = tempFolder.newFolder("models_seedvc")
        val manager = ModelStorageManager(
            modelsRootDir = modelsRoot,
            okHttpClient = client,
            hfApiBaseUrl = "https://mock.huggingface.local",
        )
        try {
            val spec = ModelStorageManager.CATALOG.first { it.engineId == GoogleTtsSeedVcEngine.ENGINE_ID }
            assertEquals("moonbox-dev/Seed-VC-v2-ONNX", spec.defaultSourceUrl)

            manager.startDownload(GoogleTtsSeedVcEngine.ENGINE_ID, spec.defaultSourceUrl).join()
            val info = manager.state.value.models.first { it.engineId == GoogleTtsSeedVcEngine.ENGINE_ID }
            assertEquals(ModelReadiness.READY, info.readiness)
            assertEquals(
                listOf(
                    "int8/campplus.onnx",
                    "int8/content.onnx",
                    "int8/estimator.onnx",
                    "int8/mel_basis.npy",
                    "int8/regulator.onnx",
                    "int8/vocoder.onnx",
                ),
                info.files.map { it.relativePath },
            )
            assertTrue(info.readinessNote.contains("Seed-VC v2 ONNX"))
        } finally {
            manager.release()
        }
    }

    @Test
    fun normalizesHfTokenStrippingBearerQuotesWhitespaceAndInvisibleChars() {
        assertEquals("hf_abc123", ModelStorageManager.normalizeHfToken("  Bearer hf_abc123 \r\n"))
        assertEquals("hf_abc123", ModelStorageManager.normalizeHfToken("\"bearer hf_abc123\""))
        assertEquals("hf_abc123", ModelStorageManager.normalizeHfToken("\u3000\u200B'hf_abc123'\uFEFF"))
        assertEquals("hf_abc123", ModelStorageManager.normalizeHfToken("Bearer Bearer hf_abc123"))
        assertEquals("", ModelStorageManager.normalizeHfToken("   \n\t  "))
        assertEquals("https://huggingface.co/gradium/phonon-40m-ja/resolve/main/config.json",
            ModelStorageManager.normalizeHuggingFaceUrl("http://www.huggingface.co/gradium/phonon-40m-ja/resolve/main/config.json"))
        assertEquals("https://huggingface.co/gradium/phonon-40m-ja/resolve/main/config.json",
            ModelStorageManager.normalizeHuggingFaceUrl("https://hf.co/gradium/phonon-40m-ja/resolve/main/config.json"))
    }

    @Test
    fun selectsOnlyQ8GgufForPhononWhenBothQ4kAndQ8Exist() = runBlocking {
        val q8Payload = ByteArray(1024) { 0x22 }
        val cfgPayload = """{"sample_rate":24000}""".toByteArray()
        val voicePayload = ByteArray(256) { 0x55 }
        val treeJson = """
            [
              {"type":"file","path":"config.json","size":${cfgPayload.size}},
              {"type":"file","path":"default-voice.safetensors","size":${voicePayload.size}},
              {"type":"file","path":"model.q4k.gguf","size":99999},
              {"type":"file","path":"model.q8.gguf","size":${q8Payload.size}},
              {"type":"file","path":"model.safetensors","size":99999}
            ]
        """.trimIndent().toByteArray()

        val client = fakeHttpClient(
            mapOf(
                "/api/models/gradium/phonon-40m-ja/tree/main" to treeJson,
                "/gradium/phonon-40m-ja/resolve/main/config.json" to cfgPayload,
                "/gradium/phonon-40m-ja/resolve/main/default-voice.safetensors" to voicePayload,
                "/gradium/phonon-40m-ja/resolve/main/model.q8.gguf" to q8Payload,
            ),
        )
        val manager = ModelStorageManager(
            modelsRootDir = tempFolder.newFolder("models_phonon_q8"),
            okHttpClient = client,
            hfApiBaseUrl = "https://mock.huggingface.local",
        )
        try {
            manager.startDownload(PhononTtsEngine.ENGINE_ID, "gradium/phonon-40m-ja").join()
            val info = manager.state.value.models.first { it.engineId == PhononTtsEngine.ENGINE_ID }
            assertEquals(ModelReadiness.READY, info.readiness)
            assertEquals(
                listOf("config.json", "default-voice.safetensors", "model.q8.gguf"),
                info.files.map { it.relativePath },
            )
        } finally {
            manager.release()
        }
    }

    @Test
    fun diagnosesFineGrainedMissingGatedPermissionAndUnacceptedTerms() = runBlocking {
        val treeJson = """[{"type":"file","path":"config.json","size":100}]""".toByteArray()
        val client = OkHttpClient.Builder()
            .addInterceptor { chain ->
                val req = chain.request()
                val auth = req.header("Authorization")
                val path = req.url.encodedPath
                when {
                    path == "/api/models/gradium/phonon-40m-ja/tree/main" ->
                        Response.Builder().request(req).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                            .body(treeJson.toResponseBody("application/json".toMediaType())).build()
                    path == "/api/whoami-v2" && auth == "Bearer hf_fg_no_gated" ->
                        Response.Builder().request(req).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                            .body(
                                """{"name":"alice","auth":{"accessToken":{"role":"write","fineGrained":{"canReadGatedRepos":false,"scoped":[]}}}}"""
                                    .toResponseBody("application/json".toMediaType()),
                            ).build()
                    path == "/api/whoami-v2" && auth == "Bearer hf_valid_not_agreed" ->
                        Response.Builder().request(req).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                            .body(
                                """{"name":"bob","auth":{"accessToken":{"role":"read"}}}"""
                                    .toResponseBody("application/json".toMediaType()),
                            ).build()
                    path == "/api/whoami-v2" && auth == "Bearer hf_valid_ok" ->
                        Response.Builder().request(req).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                            .body(
                                """{"name":"carol","auth":{"accessToken":{"role":"read"}}}"""
                                    .toResponseBody("application/json".toMediaType()),
                            ).build()
                    path == "/api/whoami-v2" ->
                        Response.Builder().request(req).protocol(Protocol.HTTP_1_1).code(401).message("Unauthorized")
                            .body("""{"error":"Invalid username or password."}""".toResponseBody("application/json".toMediaType()))
                            .build()
                    path == "/gradium/phonon-40m-ja/resolve/main/config.json" && auth == "Bearer hf_valid_ok" ->
                        Response.Builder().request(req).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                            .body("""{}""".toResponseBody("application/json".toMediaType())).build()
                    path == "/gradium/phonon-40m-ja/resolve/main/config.json" ->
                        Response.Builder().request(req).protocol(Protocol.HTTP_1_1).code(403).message("Forbidden")
                            .header("X-Error-Code", "GatedRepo")
                            .header("X-Error-Message", "Access to model gradium/phonon-40m-ja is restricted.")
                            .body("Access restricted".toResponseBody("text/plain".toMediaType())).build()
                    else ->
                        Response.Builder().request(req).protocol(Protocol.HTTP_1_1).code(404).message("Not Found")
                            .body("Not Found".toResponseBody("text/plain".toMediaType())).build()
                }
            }
            .build()

        val manager = ModelStorageManager(
            modelsRootDir = tempFolder.newFolder("models_diag"),
            okHttpClient = client,
            hfApiBaseUrl = "https://mock.huggingface.local",
        )
        try {
            // Case 1: Fine-grained token without gated repo read permission
            manager.startDownload(PhononTtsEngine.ENGINE_ID, "gradium/phonon-40m-ja", "Bearer hf_fg_no_gated").join()
            val msg1 = manager.state.value.models.first { it.engineId == PhononTtsEngine.ENGINE_ID }.lastMessage
            assertTrue("Expected fine-grained hint, got: $msg1", msg1.contains("Fine-grained") && msg1.contains("alice"))

            // Case 2: Valid classic token but user hasn't agreed to gated terms
            manager.startDownload(PhononTtsEngine.ENGINE_ID, "gradium/phonon-40m-ja", "hf_valid_not_agreed").join()
            val msg2 = manager.state.value.models.first { it.engineId == PhononTtsEngine.ENGINE_ID }.lastMessage
            assertTrue("Expected terms agreement hint, got: $msg2", msg2.contains("利用規約に同意") && msg2.contains("bob"))

            // Case 3: Invalid token
            manager.startDownload(PhononTtsEngine.ENGINE_ID, "gradium/phonon-40m-ja", "hf_bad_token").join()
            val msg3 = manager.state.value.models.first { it.engineId == PhononTtsEngine.ENGINE_ID }.lastMessage
            assertTrue("Expected invalid token hint, got: $msg3", msg3.contains("無効または期限切れ"))

            // Case 4: verifyHfToken for OK and error states
            manager.verifyHfToken("hf_valid_ok").join()
            assertTrue(manager.state.value.hfTokenStatus.startsWith("OK: carol"))

            manager.verifyHfToken("hf_fg_no_gated").join()
            assertTrue(manager.state.value.hfTokenStatus.contains("Gated リポジトリ読取権限が OFF"))
        } finally {
            manager.release()
        }
    }
}
