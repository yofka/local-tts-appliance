package com.wearai.localtts.chibi

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.os.Debug
import android.provider.Settings
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

/**
 * Ultra-lightweight pure-Android-View settings & setup screen (zero Jetpack Compose overhead).
 * Serves as both the launcher setup activity and Android TTS Settings' `settingsActivity`.
 */
class ChibiSettingsActivity : Activity() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var prefs: ChibiPrefs
    private var downloadJob: Job? = null
    private var testTts: TextToSpeech? = null

    private lateinit var preferredStatusView: TextView
    private lateinit var modelStatusView: TextView
    private lateinit var runtimeStatusView: TextView
    private lateinit var downloadProgressBar: ProgressBar
    private lateinit var downloadCoreBtn: Button
    private lateinit var downloadMecariBtn: Button
    private lateinit var sampleInput: EditText

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = ChibiPrefs(applicationContext)
        setContentView(buildContentView())
        refreshStatus()
    }

    override fun onResume() {
        super.onResume()
        refreshStatus()
    }

    override fun onDestroy() {
        downloadJob?.cancel()
        runCatching { testTts?.shutdown() }
        testTts = null
        scope.cancel()
        super.onDestroy()
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()

    private fun buildContentView(): View {
        val cfg = prefs.load()
        val root = ScrollView(this).apply {
            isFillViewport = true
        }
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(20), dp(16), dp(24))
        }
        root.addView(col)

        col.addView(titleText("Chibi-TTS 超軽量オフライン音声エンジン"))
        col.addView(bodyText("Android の「テキスト読み上げの優先エンジン」専用モジュールです（ONNX/Compose/HTTP サーバー非搭載）。"))

        // 1. Preferred Engine status
        col.addView(sectionHeader("1. Android 優先エンジン設定"))
        preferredStatusView = bodyText("")
        col.addView(preferredStatusView)
        col.addView(
            Button(this).apply {
                text = "Android のテキスト読み上げ設定を開く"
                setOnClickListener { openAndroidTtsSettings() }
            },
        )

        // 2. Models
        col.addView(sectionHeader("2. モデルデータ (Apache-2.0・オフライン動作)"))
        modelStatusView = bodyText("")
        col.addView(modelStatusView)
        downloadProgressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            visibility = View.GONE
        }
        col.addView(downloadProgressBar)
        downloadCoreBtn = Button(this).apply {
            text = "最軽量パックをダウンロード (約10MB: chibi-tts + chibi-yomi)"
            setOnClickListener { startDownload(ChibiModelManager.CORE_YOMI_BUNDLE) }
        }
        col.addView(downloadCoreBtn)
        downloadMecariBtn = Button(this).apply {
            text = "任意: Google Mecari 辞書を追加ダウンロード (約25MB)"
            setOnClickListener { startDownload(listOf(ChibiModelManager.MECARI_ASSET)) }
        }
        col.addView(downloadMecariBtn)

        // 3. Voice & Reader & Speed & Idle Unload
        col.addView(sectionHeader("3. 話者・読みフロントエンド・省メモリ設定"))
        col.addView(bodyText("話者 (24 kHz)"))
        val voiceGroup = RadioGroup(this).apply { orientation = RadioGroup.HORIZONTAL }
        val yamatoRb = RadioButton(this).apply { id = View.generateViewId(); text = "Yamato (男性)" }
        val mioRb = RadioButton(this).apply { id = View.generateViewId(); text = "Mio (女性)" }
        voiceGroup.addView(yamatoRb)
        voiceGroup.addView(mioRb)
        voiceGroup.check(if (cfg.voiceId == "mio") mioRb.id else yamatoRb.id)
        voiceGroup.setOnCheckedChangeListener { _, checkedId ->
            val v = if (checkedId == mioRb.id) "mio" else "yamato"
            prefs.save(prefs.load().copy(voiceId = v))
            refreshStatus()
        }
        col.addView(voiceGroup)

        col.addView(bodyText("読み解析"))
        val readerGroup = RadioGroup(this).apply { orientation = RadioGroup.VERTICAL }
        val yomiRb = RadioButton(this).apply { id = View.generateViewId(); text = ChibiReaderMode.CHIBI_YOMI.label }
        val mecariRb = RadioButton(this).apply { id = View.generateViewId(); text = ChibiReaderMode.MECARI.label }
        readerGroup.addView(yomiRb)
        readerGroup.addView(mecariRb)
        readerGroup.check(if (cfg.readerMode == ChibiReaderMode.MECARI) mecariRb.id else yomiRb.id)
        readerGroup.setOnCheckedChangeListener { _, checkedId ->
            val m = if (checkedId == mecariRb.id) ChibiReaderMode.MECARI else ChibiReaderMode.CHIBI_YOMI
            prefs.save(prefs.load().copy(readerMode = m))
            refreshStatus()
        }
        col.addView(readerGroup)

        col.addView(bodyText("標準話速"))
        val speedRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val speedGroup = RadioGroup(this).apply { orientation = RadioGroup.HORIZONTAL }
        val speeds = listOf(0.8f to "0.8x", 1.0f to "1.0x", 1.2f to "1.2x", 1.4f to "1.4x")
        speeds.forEach { (spd, label) ->
            val rb = RadioButton(this).apply {
                id = View.generateViewId()
                text = label
                tag = spd
            }
            speedGroup.addView(rb)
            if (kotlin.math.abs(cfg.speechSpeed - spd) < 0.05f) speedGroup.check(rb.id)
        }
        speedGroup.setOnCheckedChangeListener { group, checkedId ->
            val rb = group.findViewById<RadioButton>(checkedId)
            val spd = (rb?.tag as? Float) ?: 1.0f
            prefs.save(prefs.load().copy(speechSpeed = spd))
            refreshStatus()
        }
        speedRow.addView(speedGroup)
        col.addView(speedRow)

        col.addView(bodyText("無操作時の自動 V8 メモリ解放"))
        val idleGroup = RadioGroup(this).apply { orientation = RadioGroup.HORIZONTAL }
        val idleOptions = listOf(30 to "30秒", 60 to "60秒(推奨)", 180 to "3分", 0 to "常駐")
        idleOptions.forEach { (sec, label) ->
            val rb = RadioButton(this).apply {
                id = View.generateViewId()
                text = label
                tag = sec
            }
            idleGroup.addView(rb)
            if (cfg.idleUnloadSec == sec) idleGroup.check(rb.id)
        }
        idleGroup.setOnCheckedChangeListener { group, checkedId ->
            val rb = group.findViewById<RadioButton>(checkedId)
            val sec = (rb?.tag as? Int) ?: 60
            prefs.save(prefs.load().copy(idleUnloadSec = sec))
            refreshStatus()
        }
        col.addView(idleGroup)

        // 4. Test speech & Memory
        col.addView(sectionHeader("4. 動作確認・メモリ状態"))
        sampleInput = EditText(this).apply {
            setText("こんにちは。チビティーティーエス専用エンジンのテストです。")
        }
        col.addView(sampleInput)

        val btnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.START
        }
        btnRow.addView(
            Button(this).apply {
                text = "テスト読み上げ"
                setOnClickListener { runTestSpeech() }
            },
        )
        btnRow.addView(
            Button(this).apply {
                text = "V8 メモリを今すぐ解放"
                setOnClickListener {
                    ChibiEngineHost.getInstance(applicationContext).unloadNowAsync()
                    scope.launch {
                        kotlinx.coroutines.delay(250)
                        refreshStatus()
                    }
                }
            },
        )
        col.addView(btnRow)

        runtimeStatusView = bodyText("")
        col.addView(runtimeStatusView)

        return root
    }

    private fun titleText(text: String): TextView = TextView(this).apply {
        this.text = text
        textSize = 19f
        setPadding(0, 0, 0, dp(6))
    }

    private fun sectionHeader(text: String): TextView = TextView(this).apply {
        this.text = text
        textSize = 15f
        setPadding(0, dp(14), 0, dp(4))
    }

    private fun bodyText(text: String): TextView = TextView(this).apply {
        this.text = text
        textSize = 13f
        setPadding(0, dp(2), 0, dp(4))
    }

    private fun refreshStatus() {
        val currentDefault = runCatching {
            Settings.Secure.getString(contentResolver, "tts_default_synth").orEmpty()
        }.getOrDefault("")
        val isPreferred = currentDefault == packageName
        preferredStatusView.text = if (isPreferred) {
            "状態: ✅ 優先エンジンに設定済み ($packageName)"
        } else {
            "状態: 未設定（現在の優先エンジン: ${currentDefault.ifBlank { "不明" }}）\n下のボタンから「Chibi-TTS (超軽量オフライン)」を選択してください。"
        }

        val dirs = ChibiModelManager.candidateModelDirs(applicationContext)
        val yomiReady = ChibiModelManager.resolveModels(dirs, ChibiReaderMode.CHIBI_YOMI) != null
        val mecariReady = ChibiModelManager.resolveModels(dirs, ChibiReaderMode.MECARI) != null
        val dirPath = ChibiModelManager.primaryModelDir(applicationContext).absolutePath
        modelStatusView.text = buildString {
            append("chibi-yomi (10MB): ").append(if (yomiReady) "✅ 配置済み" else "❌ 未配置")
            append("\nGoogle Mecari (25MB): ").append(if (mecariReady) "✅ 配置済み" else "未配置 (任意)")
            append("\n配置先: ").append(dirPath)
        }

        val mem = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }
        val pssMb = mem.totalPss / 1024.0
        val host = ChibiEngineHost.getInstance(applicationContext)
        val cfg = prefs.load()
        runtimeStatusView.text = "エンジン状態: ${host.diagnostics}\n" +
            "アプリ本体 PSS: ${"%.1f".format(pssMb)} MB | 設定: voice=${cfg.voiceId}, reader=${cfg.readerMode.id}, speed=${"%.1fx".format(cfg.speechSpeed)}, 自動解放=${cfg.idleUnloadSec}s"
    }

    private fun startDownload(assets: List<ChibiDownloadAsset>) {
        downloadJob?.cancel()
        downloadCoreBtn.isEnabled = false
        downloadMecariBtn.isEnabled = false
        downloadProgressBar.visibility = View.VISIBLE
        downloadProgressBar.progress = 0

        downloadJob = scope.launch {
            try {
                val targetDir = ChibiModelManager.primaryModelDir(applicationContext)
                ChibiModelManager.downloadAssets(targetDir, assets) { p ->
                    val pct = if (p.totalBytes > 0L) ((p.bytesDone * 100L) / p.totalBytes).toInt().coerceIn(0, 100) else 0
                    scope.launch {
                        downloadProgressBar.progress = pct
                        modelStatusView.text = "ダウンロード中 (${p.fileIndex + 1}/${p.totalFiles}): ${p.fileName} ($pct%)"
                    }
                }
                refreshStatus()
            } catch (t: Throwable) {
                modelStatusView.text = "ダウンロードエラー: ${t.message ?: t::class.simpleName}"
            } finally {
                downloadProgressBar.visibility = View.GONE
                downloadCoreBtn.isEnabled = true
                downloadMecariBtn.isEnabled = true
            }
        }
    }

    private fun runTestSpeech() {
        val text = sampleInput.text?.toString().orEmpty().trim()
        if (text.isEmpty()) return
        val startedAtMs = System.currentTimeMillis()
        runtimeStatusView.text = "テスト読み上げを開始中..."
        runCatching { testTts?.shutdown() }
        testTts = TextToSpeech(
            applicationContext,
            { status ->
                scope.launch {
                    if (status == TextToSpeech.SUCCESS) {
                        val tts = testTts ?: return@launch
                        tts.setOnUtteranceProgressListener(
                            object : UtteranceProgressListener() {
                                override fun onStart(utteranceId: String?) {
                                    val ttfa = System.currentTimeMillis() - startedAtMs
                                    scope.launch {
                                        runtimeStatusView.text = "再生中 (開始まで ${ttfa}ms)\n${ChibiEngineHost.getInstance(applicationContext).diagnostics}"
                                    }
                                }

                                override fun onDone(utteranceId: String?) {
                                    scope.launch { refreshStatus() }
                                }

                                @Deprecated("Deprecated in Java")
                                override fun onError(utteranceId: String?) {
                                    scope.launch {
                                        runtimeStatusView.text = "再生エラー\n${ChibiEngineHost.getInstance(applicationContext).diagnostics}"
                                    }
                                }

                                override fun onError(utteranceId: String?, errorCode: Int) {
                                    scope.launch {
                                        runtimeStatusView.text = "再生エラー (code=$errorCode)\n${ChibiEngineHost.getInstance(applicationContext).diagnostics}"
                                    }
                                }
                            },
                        )
                        val langRc = tts.setLanguage(Locale.JAPAN)
                        val cfg = prefs.load()
                        tts.setSpeechRate(cfg.speechSpeed)
                        runtimeStatusView.text = "合成中... (langRc=$langRc)"
                        val rc = tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, "chibi_test")
                        if (rc != TextToSpeech.SUCCESS) {
                            runtimeStatusView.text = "再生エラー (code=$rc, langRc=$langRc)"
                        }
                    } else {
                        runtimeStatusView.text = "TextToSpeech 初期化失敗 (status=$status)"
                    }
                }
            },
            packageName,
        )
    }

    private fun openAndroidTtsSettings() {
        val intents = listOf(
            Intent("com.android.settings.TTS_SETTINGS"),
            Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS),
            Intent(Settings.ACTION_SETTINGS),
        )
        for (intent in intents) {
            if (runCatching { startActivity(intent) }.isSuccess) return
        }
    }
}
