package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.net.TtsWebSocketServer
import com.wearai.localtts.server.ui.DashboardSectionId
import com.wearai.localtts.server.ui.ManualLauncher
import com.wearai.localtts.server.ui.resolveActiveDashboardSection
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.Request
import org.junit.Assert.assertEquals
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
}
