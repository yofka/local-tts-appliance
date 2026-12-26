package com.wearai.localtts.server.ui

import android.annotation.SuppressLint
import android.os.Bundle
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.server.service.TtsForegroundService
import kotlinx.coroutines.launch

/**
 * In-app offline browser displaying the multilingual routing HTML manual with full JavaScript
 * support (sticky current-section bar, bottom-sheet TOC, smooth heading jump, interactive routing
 * simulator) and a one-tap option to open the same manual in an external browser.
 */
class ManualViewerActivity : ComponentActivity() {

    private var webViewRef: WebView? = null

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val initialAnchor = intent.getStringExtra(EXTRA_ANCHOR).orEmpty()
        val initialPort = intent.getIntExtra(EXTRA_SERVER_PORT, TtsProtocolConstants.DEFAULT_PORT)
        val initialRunning = intent.getBooleanExtra(EXTRA_SERVER_RUNNING, false)
        val assetUrl = ManualLauncher.buildAssetUrl(initialAnchor)

        onBackPressedDispatcher.addCallback(
            this,
            object : OnBackPressedCallback(true) {
                override fun handleOnBackPressed() {
                    val wv = webViewRef
                    if (wv != null && wv.canGoBack()) {
                        wv.goBack()
                    } else {
                        finish()
                    }
                }
            },
        )

        setContent {
            MaterialTheme {
                val snackbarHostState = remember { SnackbarHostState() }
                val scope = rememberCoroutineScope()

                Scaffold(
                    contentWindowInsets = WindowInsets.safeDrawing,
                    snackbarHost = { SnackbarHost(hostState = snackbarHostState) },
                    topBar = {
                        Surface(
                            tonalElevation = 2.dp,
                            modifier = Modifier
                                .fillMaxWidth()
                                .statusBarsPadding(),
                        ) {
                            Column(modifier = Modifier.fillMaxWidth()) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 8.dp, vertical = 4.dp),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    TextButton(onClick = { finish() }) {
                                        Text("← 戻る")
                                    }
                                    Text(
                                        text = "多言語ルーティング マニュアル",
                                        style = MaterialTheme.typography.titleSmall,
                                        fontWeight = FontWeight.SemiBold,
                                    )
                                    TextButton(
                                        onClick = {
                                            val liveState = TtsForegroundService.state.value
                                            val running = liveState.isRunning || initialRunning
                                            val port = if (liveState.port > 0) liveState.port else initialPort
                                            ManualLauncher.openInExternalBrowser(
                                                context = this@ManualViewerActivity,
                                                anchor = initialAnchor,
                                                serverPort = port,
                                                isServerRunning = running,
                                            ).onFailure { err ->
                                                scope.launch {
                                                    snackbarHostState.showSnackbar("外部ブラウザ起動エラー: ${err.message}")
                                                }
                                            }
                                        },
                                    ) {
                                        Text("外部ブラウザ")
                                    }
                                }
                                HorizontalDivider()
                            }
                        }
                    },
                ) { padding ->
                    AndroidView(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(padding),
                        factory = { ctx ->
                            WebView(ctx).apply {
                                webViewRef = this
                                settings.javaScriptEnabled = true
                                settings.domStorageEnabled = false
                                settings.allowFileAccess = true
                                settings.allowContentAccess = false
                                settings.builtInZoomControls = false
                                settings.displayZoomControls = false
                                settings.cacheMode = WebSettings.LOAD_NO_CACHE
                                webViewClient = WebViewClient()
                                loadUrl(assetUrl)
                            }
                        },
                    )
                }
            }
        }
    }

    override fun onDestroy() {
        webViewRef?.destroy()
        webViewRef = null
        super.onDestroy()
    }

    companion object {
        const val EXTRA_ANCHOR = "manual_anchor"
        const val EXTRA_SERVER_PORT = "manual_server_port"
        const val EXTRA_SERVER_RUNNING = "manual_server_running"
    }
}
