package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
import com.wearai.localtts.server.model.ManagedModelInfo
import com.wearai.localtts.server.model.ModelDownloadProgress
import com.wearai.localtts.server.model.ModelManagerUiState
import com.wearai.localtts.server.model.ModelReadiness
import com.wearai.localtts.server.model.ModelStorageManager
import com.wearai.localtts.server.net.TtsWebSocketServer
import com.wearai.localtts.server.ui.DashboardSectionId
import com.wearai.localtts.server.ui.ManualLauncher
import com.wearai.localtts.server.ui.ModelManagerToc
import com.wearai.localtts.server.ui.TocBadgeTone
import com.wearai.localtts.server.ui.buildModelManagerSummaryText
import com.wearai.localtts.server.ui.buildModelManagerTocEntries
import com.wearai.localtts.server.ui.buildModelManagerTocSubtitle
import com.wearai.localtts.server.ui.resolveActiveDashboardSection
import com.wearai.localtts.server.ui.resolveActiveModelManagerSection
import com.wearai.localtts.server.ui.shortModelTocLabel
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.Request
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.ServerSocket
import java.nio.file.Files

class ManualAndDashboardTocTest {

    @Test
    fun manualLauncherNormalizesAnchorsAndBuildsAssetAndHttpUrls() {
        assertEquals("", ManualLauncher.normalizeAnchor(null))
        assertEquals("", ManualLauncher.normalizeAnchor("   "))
        assertEquals("sec-load", ManualLauncher.normalizeAnchor("#sec-load"))
        assertEquals("sec-detect", ManualLauncher.normalizeAnchor("sec-detect;drop"))

        assertEquals(
            "file:///android_asset/manual/multilingual_routing_manual.html",
            ManualLauncher.buildAssetUrl(null),
        )
        assertEquals(
            "file:///android_asset/manual/multilingual_routing_manual.html#sec-load",
            ManualLauncher.buildAssetUrl("#sec-load"),
        )
        assertEquals(
            "http://127.0.0.1:8765/docs/multilingual-routing",
            ManualLauncher.buildLocalHttpUrl(8765, null),
        )
        assertEquals(
            "http://127.0.0.1:9000/docs/multilingual-routing#sec-detect",
            ManualLauncher.buildLocalHttpUrl(9000, "sec-detect"),
        )
    }

    @Test
    fun resolveActiveDashboardSectionTracksScrollPositionAcrossCardsAndSubsections() {
        val offsets = mapOf(
            DashboardSectionId.SYSTEM_TTS to 120,
            DashboardSectionId.ENGINE_SWITCH to 420,
            DashboardSectionId.MULTILINGUAL_ROUTING to 950,
            DashboardSectionId.LOOPBACK_TEST to 1480,
            DashboardSectionId.NETWORK_ENDPOINTS to 2200,
            DashboardSectionId.DEVICE_STATUS to 2500,
            DashboardSectionId.SELF_TEST to 2850,
        )

        // Empty offsets falls back to top card
        assertEquals(
            DashboardSectionId.SYSTEM_TTS,
            resolveActiveDashboardSection(scrollY = 500, sectionOffsets = emptyMap()),
        )

        assertEquals(
            DashboardSectionId.SYSTEM_TTS,
            resolveActiveDashboardSection(scrollY = 0, sectionOffsets = offsets, thresholdPx = 80),
        )
        assertEquals(
            DashboardSectionId.ENGINE_SWITCH,
            resolveActiveDashboardSection(scrollY = 360, sectionOffsets = offsets, thresholdPx = 80),
        )
        assertEquals(
            DashboardSectionId.MULTILINGUAL_ROUTING,
            resolveActiveDashboardSection(scrollY = 920, sectionOffsets = offsets, thresholdPx = 80),
        )
        assertEquals(
            DashboardSectionId.LOOPBACK_TEST,
            resolveActiveDashboardSection(scrollY = 1450, sectionOffsets = offsets, thresholdPx = 80),
        )
        assertEquals(
            DashboardSectionId.NETWORK_ENDPOINTS,
            resolveActiveDashboardSection(scrollY = 2180, sectionOffsets = offsets, thresholdPx = 80),
        )
        assertEquals(
            DashboardSectionId.DEVICE_STATUS,
            resolveActiveDashboardSection(scrollY = 2480, sectionOffsets = offsets, thresholdPx = 80),
        )
        assertEquals(
            DashboardSectionId.SELF_TEST,
            resolveActiveDashboardSection(scrollY = 2900, sectionOffsets = offsets, thresholdPx = 80),
        )
    }

    @Test
    fun ktorServerServesMultilingualManualHtmlOnDocsEndpoint() {
        val tempDir = Files.createTempDirectory("tts-manual-http-test").toFile()
        val port = ServerSocket(0).use { it.localPort }
        val engine = MockPcmTtsEngine()
        runBlocking { engine.initialize(null, EngineRuntimeConfig()) }
        val sampleHtml = "<!DOCTYPE html><html><body><h1>多言語ルーティング</h1></body></html>"
        val server = TtsWebSocketServer(
            host = "127.0.0.1",
            port = port,
            engineProvider = { engine },
            voiceStore = VoiceProfileStore(tempDir),
            manualHtmlProvider = { sampleHtml },
        )
        server.start(wait = false)
        try {
            val client = OkHttpClient()
            val url = ManualLauncher.buildLocalHttpUrl(port = port)
            client.newCall(Request.Builder().url(url).build()).execute().use { resp ->
                assertEquals(200, resp.code)
                val ct = resp.header("Content-Type").orEmpty()
                assertTrue("Expected text/html content-type, got: $ct", ct.contains("text/html", ignoreCase = true))
                val body = resp.body?.string().orEmpty()
                assertTrue(body.contains("多言語ルーティング"))
            }
        } finally {
            server.stop()
            runBlocking { engine.release() }
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun bundledManualAssetExistsAndContainsRequiredAnchorsAndTocControls() {
        val assetFile = File("src/main/assets/${ManualLauncher.ASSET_PATH}")
        assertTrue("Manual HTML asset must exist at ${assetFile.absolutePath}", assetFile.isFile)
        val html = assetFile.readText(Charsets.UTF_8)
        assertTrue(html.contains("id=\"${ManualLauncher.ANCHOR_CONCEPT}\""))
        assertTrue(html.contains("id=\"${ManualLauncher.ANCHOR_SIMULATOR}\""))
        assertTrue(html.contains("id=\"${ManualLauncher.ANCHOR_DETECT}\""))
        assertTrue(html.contains("id=\"${ManualLauncher.ANCHOR_LOAD}\""))
        assertTrue(html.contains("id=\"${ManualLauncher.ANCHOR_PRESETS}\""))
        assertTrue(html.contains("id=\"${ManualLauncher.ANCHOR_STEPS}\""))
        assertTrue(html.contains("id=\"${ManualLauncher.ANCHOR_PROTOCOL}\""))
        assertTrue(html.contains("id=\"${ManualLauncher.ANCHOR_TROUBLE}\""))
        assertTrue(html.contains("data-toc="))
        // Ensure zero external CDN dependencies (100% offline self-contained)
        assertTrue(!html.contains("https://"))
    }

    @Test
    fun buildModelManagerTocEntriesIncludesStorageAndAllCatalogModelsIncludingSerifu() {
        val catalogModels = ModelStorageManager.CATALOG.mapIndexed { idx, spec ->
            val readiness = when (idx % 3) {
                0 -> ModelReadiness.READY
                1 -> ModelReadiness.INCOMPLETE
                else -> ModelReadiness.NOT_INSTALLED
            }
            val progress = if (spec.engineId == SerifuTtsEngine.ENGINE_ID) {
                ModelDownloadProgress(
                    engineId = spec.engineId,
                    currentFile = "models/decoder.onnx",
                    completedFiles = 2,
                    totalFiles = 5,
                    bytesDownloaded = 67_000_000L,
                    totalBytes = 134_000_000L,
                    isIndeterminate = false,
                )
            } else {
                null
            }
            ManagedModelInfo(
                engineId = spec.engineId,
                displayName = spec.displayName,
                storageDirPath = "/data/models/${spec.engineId}",
                readiness = readiness,
                readinessNote = readiness.label,
                totalSizeBytes = 1024L * 1024L * (idx + 1),
                files = emptyList(),
                defaultSourceUrl = spec.defaultSourceUrl,
                sourceHint = spec.sourceHint,
                downloadProgress = progress,
            )
        }
        val state = ModelManagerUiState(
            modelsRootPath = "/data/models",
            totalStorageBytes = catalogModels.sumOf { it.totalSizeBytes },
            models = catalogModels,
            savedHfToken = "hf_test_token",
            isVerifyingToken = false,
        )

        val entries = buildModelManagerTocEntries(state)

        // 1 storage/HF section + all catalog models
        assertEquals(1 + ModelStorageManager.CATALOG.size, entries.size)
        assertEquals(entries.size, entries.map { it.id }.toSet().size)

        // Section 1: Storage & HF token
        val storage = entries.first()
        assertEquals(ModelManagerToc.SECTION_STORAGE_AND_TOKEN, storage.id)
        assertEquals("1", storage.numberLabel)
        assertEquals("HF保存済", storage.statusLabel)
        assertEquals(TocBadgeTone.SECONDARY, storage.statusTone)

        // Every catalog model is represented in order with sequential number labels
        ModelStorageManager.CATALOG.forEachIndexed { idx, spec ->
            val entry = entries[idx + 1]
            assertEquals(ModelManagerToc.modelSectionId(spec.engineId), entry.id)
            assertEquals((idx + 2).toString(), entry.numberLabel)
            assertEquals(spec.displayName, entry.title)
            assertTrue("shortLabel must not be blank for ${spec.engineId}", entry.shortLabel.isNotBlank())
        }

        // Serifu TTS is present with active download percentage badge
        val serifuEntry = entries.first { it.id == ModelManagerToc.modelSectionId(SerifuTtsEngine.ENGINE_ID) }
        assertEquals("Serifu TTS", serifuEntry.shortLabel)
        assertEquals("DL 50%", serifuEntry.statusLabel)
        assertEquals(TocBadgeTone.PRIMARY, serifuEntry.statusTone)

        // Status tones for non-downloading models
        val readyEntry = entries[1] // idx 0 -> READY
        assertEquals(ModelReadiness.READY.label, readyEntry.statusLabel)
        assertEquals(TocBadgeTone.SECONDARY, readyEntry.statusTone)
        val incompleteEntry = entries[2] // idx 1 -> INCOMPLETE
        assertEquals(ModelReadiness.INCOMPLETE.label, incompleteEntry.statusLabel)
        assertEquals(TocBadgeTone.TERTIARY, incompleteEntry.statusTone)
        val missingEntry = entries[3] // idx 2 -> NOT_INSTALLED
        assertEquals(ModelReadiness.NOT_INSTALLED.label, missingEntry.statusLabel)
        assertEquals(TocBadgeTone.NEUTRAL, missingEntry.statusTone)

        // Token verifying & unset states
        val verifyingEntries = buildModelManagerTocEntries(state.copy(isVerifyingToken = true))
        assertEquals("確認中", verifyingEntries.first().statusLabel)
        assertEquals(TocBadgeTone.PRIMARY, verifyingEntries.first().statusTone)
        val noTokenEntries = buildModelManagerTocEntries(state.copy(savedHfToken = ""))
        assertNull(noTokenEntries.first().statusLabel)

        // Summary & TOC subtitle reflect counts and active downloads
        val summary = buildModelManagerSummaryText(state)
        assertTrue(summary.contains("配置済み:"))
        assertTrue(summary.contains("DL中: 1"))
        val subtitle = buildModelManagerTocSubtitle(state)
        assertTrue(subtitle.contains("/${catalogModels.size}件"))
        assertTrue(subtitle.contains("DL中 1件"))
    }

    @Test
    fun shortModelTocLabelHandlesUnknownFutureModelsGracefully() {
        assertEquals("Serifu TTS", shortModelTocLabel(SerifuTtsEngine.ENGINE_ID, "Serifu TTS (日本語)"))
        assertEquals(
            "FutureTTS 2.0",
            shortModelTocLabel("future-tts-v2", "FutureTTS 2.0 (Apache-2.0・日本語対応)"),
        )
        assertEquals(
            "VeryLongExperim…",
            shortModelTocLabel("very-long-id", "VeryLongExperimentalEngineNameWithoutParens"),
        )
    }

    @Test
    fun resolveActiveModelManagerSectionTracksScrollIgnoresStaleAndHandlesBottom() {
        val state = ModelManagerUiState(
            modelsRootPath = "/data/models",
            models = ModelStorageManager.CATALOG.map { spec ->
                ManagedModelInfo(
                    engineId = spec.engineId,
                    displayName = spec.displayName,
                    storageDirPath = "/data/models/${spec.engineId}",
                    readiness = ModelReadiness.NOT_INSTALLED,
                    readinessNote = "未配置",
                    totalSizeBytes = 0L,
                    files = emptyList(),
                    defaultSourceUrl = spec.defaultSourceUrl,
                    sourceHint = spec.sourceHint,
                )
            },
        )
        val entries = buildModelManagerTocEntries(state)

        // Empty offsets falls back to first section (storage & token)
        assertEquals(
            ModelManagerToc.SECTION_STORAGE_AND_TOKEN,
            resolveActiveModelManagerSection(entries = entries, scrollY = 600, sectionOffsets = emptyMap()),
        )

        // Build monotonic offsets plus a stale removed section ID
        val offsets = mutableMapOf<String, Int>("model:removed-old-engine" to 50)
        entries.forEachIndexed { idx, entry ->
            offsets[entry.id] = 120 + idx * 500
        }

        // Top of list -> storage section
        assertEquals(
            ModelManagerToc.SECTION_STORAGE_AND_TOKEN,
            resolveActiveModelManagerSection(entries = entries, scrollY = 0, sectionOffsets = offsets, thresholdPx = 80),
        )

        // Scrolling into Serifu TTS card selects Serifu TTS
        val serifuId = ModelManagerToc.modelSectionId(SerifuTtsEngine.ENGINE_ID)
        val serifuOffset = offsets.getValue(serifuId)
        assertEquals(
            serifuId,
            resolveActiveModelManagerSection(
                entries = entries,
                scrollY = serifuOffset - 40,
                sectionOffsets = offsets,
                thresholdPx = 80,
            ),
        )

        // Reaching bottom of scroll viewport highlights the last model card even if its top is below probe
        val lastEntry = entries.last()
        assertEquals(
            lastEntry.id,
            resolveActiveModelManagerSection(
                entries = entries,
                scrollY = offsets.getValue(lastEntry.id) - 300,
                sectionOffsets = offsets,
                thresholdPx = 80,
                isAtBottom = true,
            ),
        )

        // Empty entries fallback safety
        assertEquals(
            ModelManagerToc.SECTION_STORAGE_AND_TOKEN,
            resolveActiveModelManagerSection(entries = emptyList(), scrollY = 0, sectionOffsets = offsets),
        )
    }
}
