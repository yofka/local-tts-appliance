package com.wearai.localtts.chibi

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.Debug
import android.provider.Settings
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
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
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.util.Locale

/**
 * Pure Android Views settings & setup screen running in isolated `:ui` process so UI/Graphics
 * memory never inflates the resident [ChibiSystemTtsService] background process.
 */
class ChibiSettingsActivity : Activity() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private lateinit var prefs: ChibiPrefs
    private var downloadJob: Job? = null
    private var testTts: TextToSpeech? = null

    private lateinit var preferredStatusView: TextView
    private lateinit var backendChipSummaryView: TextView
    private val backendChipButtons = LinkedHashMap<ChibiBackendMode, TextView>()
    private lateinit var modelStatusView: TextView
    private lateinit var downloadProgressBar: ProgressBar
    private lateinit var downloadCoreBtn: Button
    private lateinit var modelFileGroup: RadioGroup
    private lateinit var voiceGroup: RadioGroup
    private lateinit var runtimeStatusView: TextView
    private lateinit var sampleInput: EditText

    private var renderedModelFiles: List<String> = emptyList()
    private var renderedVoices: List<String> = emptyList()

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

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private fun buildContentView(): View {
        val cfg = prefs.load()
        val root = ScrollView(this)
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(20), dp(16), dp(28))
        }
        root.addView(col, ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

        col.addView(titleText("Chibi-TTS 超軽量オフライン音声エンジン"))
        col.addView(bodyText("chibi-yomi 専業・UI/:ui プロセス分離・ONNX/Compose/Mecari 非搭載の最小システム TTS です。"))

        // 1. System Preferred Engine
        col.addView(sectionHeader("1. Android 優先エンジン設定"))
        preferredStatusView = bodyText("")
        col.addView(preferredStatusView)
        col.addView(
            Button(this).apply {
                text = "Android のテキスト読み上げ設定を開く"
                setOnClickListener { openAndroidTtsSettings() }
            },
        )

        // 2. Runtime Backend Chip Selector (Native ARM64 vs Wasm/V8)
        col.addView(sectionHeader("2. 実行エンジン方式 (モデル選択チップ)"))
        val chipRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, dp(4), 0, dp(4))
        }
        ChibiBackendMode.entries.forEachIndexed { idx, mode ->
            val chip = TextView(this).apply {
                text = mode.chipLabel
                textSize = 12.5f
                gravity = Gravity.CENTER
                setPadding(dp(12), dp(9), dp(12), dp(9))
                isClickable = true
                isFocusable = true
                setOnClickListener {
                    prefs.save(prefs.load().copy(backendMode = mode))
                    requestServiceUnload()
                    refreshStatus()
                }
            }
            val lp = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                if (idx > 0) leftMargin = dp(8)
            }
            chipRow.addView(chip, lp)
            backendChipButtons[mode] = chip
        }
        col.addView(chipRow)
        backendChipSummaryView = bodyText("")
        col.addView(backendChipSummaryView)

        // 3. Models (~10 MB Apache-2.0) + Custom add-voice .gguf
        col.addView(sectionHeader("3. モデルデータ (約10MB・オフライン動作)"))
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

        col.addView(bodyText("使用する TTS モデル (.gguf / chibi-tts add-voice 追加モデル対応)"))
        modelFileGroup = RadioGroup(this).apply { orientation = RadioGroup.VERTICAL }
        col.addView(modelFileGroup)

        // 4. Voice & Speed & Idle Unload
        col.addView(sectionHeader("4. 話者・省メモリ設定"))
        col.addView(bodyText("話者 (24 kHz・カスタム声は初回読み上げ後に自動検出)"))
        voiceGroup = RadioGroup(this).apply { orientation = RadioGroup.VERTICAL }
        col.addView(voiceGroup)

        col.addView(bodyText("標準話速"))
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
        col.addView(speedGroup)

        col.addView(bodyText("無操作時の自動メモリ解放"))
        val idleGroup = RadioGroup(this).apply { orientation = RadioGroup.HORIZONTAL }
        val idleChoices = listOf(10 to "10秒", 15 to "15秒(推奨)", 60 to "60秒", 0 to "常駐")
        idleChoices.forEach { (sec, label) ->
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
            val sec = (rb?.tag as? Int) ?: ChibiConfig.DEFAULT_IDLE_UNLOAD_SEC
            prefs.save(prefs.load().copy(idleUnloadSec = sec))
            refreshStatus()
        }
        col.addView(idleGroup)

        // 5. Test speech & Memory
        col.addView(sectionHeader("5. 動作確認・メモリ状態"))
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
                text = "エンジンメモリを今すぐ解放"
                setOnClickListener {
                    requestServiceUnload()
                    scope.launch {
                        delay(350)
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

        val cfg = prefs.load()
        updateBackendChips(cfg.backendMode)
        val dirs = ChibiModelManager.candidateModelDirs(applicationContext)
        val resolved = ChibiModelManager.resolveModels(dirs, cfg.preferredTtsFileName)
        val ttsFiles = ChibiModelManager.listTtsModelFiles(dirs)
        val dirPath = ChibiModelManager.primaryModelDir(applicationContext).absolutePath
        modelStatusView.text = buildString {
            append("chibi-tts + chibi-yomi (10MB): ").append(if (resolved != null) "✅ 配置済み (${resolved.ttsFile.name})" else "❌ 未配置")
            append("\n配置先: ").append(dirPath)
            append("\n※ chibi-tts add-voice で作った .gguf を上記フォルダに置くと選択できます")
        }

        rebuildModelFileChoices(ttsFiles.map { it.name }, cfg.preferredTtsFileName)

        val status = prefs.loadStatus()
        val voices = status.availableVoices.ifEmpty { ChibiConfig.BUILTIN_VOICES }
        rebuildVoiceChoices(voices, cfg.voiceId)

        val uiPssMb = runCatching {
            val mem = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }
            mem.totalPss / 1024.0
        }.getOrDefault(0.0)

        runtimeStatusView.text = buildString {
            append("エンジン状態: ").append(status.diagnostics)
            status.lastSynthSummary?.let { append("\n直近合成: ").append(it) }
            status.lastError?.let { append("\n直近エラー: ").append(it) }
            append("\nサービス本体 PSS: ")
            if (status.servicePssMb > 0.0) {
                append("${"%.1f".format(status.servicePssMb)} MB")
            } else {
                append("未起動 (0 MB)")
            }
            append(" | 設定画面(:ui) PSS: ${"%.1f".format(uiPssMb)} MB")
            append("\n設定: mode=${cfg.backendMode.id}, voice=${cfg.voiceId}, speed=${"%.1fx".format(cfg.speechSpeed)}, 自動解放=${if (cfg.idleUnloadSec == 0) "常駐" else "${cfg.idleUnloadSec}s"}")
        }
    }

    private fun updateBackendChips(selected: ChibiBackendMode) {
        val nativeOk = ChibiNativeBridge.isAvailable()
        backendChipButtons.forEach { (mode, chip) ->
            val isSelected = mode == selected
            val bg = GradientDrawable().apply {
                cornerRadius = dp(18).toFloat()
                if (isSelected) {
                    setColor(Color.parseColor("#1B6EF3"))
                    setStroke(dp(1), Color.parseColor("#1B6EF3"))
                } else {
                    setColor(Color.parseColor("#22888888"))
                    setStroke(dp(1), Color.parseColor("#66888888"))
                }
            }
            chip.background = bg
            chip.setTextColor(if (isSelected) Color.WHITE else Color.parseColor("#CCCCCC"))
        }
        backendChipSummaryView.text = buildString {
            append("選択中: ").append(selected.summary)
            if (selected == ChibiBackendMode.NATIVE_ARM64 && !nativeOk) {
                append("\n※ この端末 ABI ではネイティブ .so 非対応のため Wasm/V8 へ自動フォールバックします")
            }
        }
    }

    private fun rebuildModelFileChoices(fileNames: List<String>, selectedName: String) {
        val normalized = if (fileNames.isEmpty()) listOf("(モデル未配置)") else fileNames
        if (normalized == renderedModelFiles && modelFileGroup.childCount > 0) return
        renderedModelFiles = normalized
        modelFileGroup.setOnCheckedChangeListener(null)
        modelFileGroup.removeAllViews()
        if (fileNames.isEmpty()) {
            modelFileGroup.addView(
                RadioButton(this).apply {
                    id = View.generateViewId()
                    text = "(未配置 — 上のボタンからダウンロードしてください)"
                    isEnabled = false
                },
            )
            return
        }
        val activeName = selectedName.ifBlank { fileNames.first() }
        var checkedId = -1
        fileNames.forEach { name ->
            val rb = RadioButton(this).apply {
                id = View.generateViewId()
                text = name
                tag = name
            }
            modelFileGroup.addView(rb)
            if (name.equals(activeName, ignoreCase = true)) checkedId = rb.id
        }
        if (checkedId != -1) {
            modelFileGroup.check(checkedId)
        } else if (modelFileGroup.childCount > 0) {
            modelFileGroup.check(modelFileGroup.getChildAt(0).id)
        }
        modelFileGroup.setOnCheckedChangeListener { group, id ->
            val rb = group.findViewById<RadioButton>(id)
            val chosen = (rb?.tag as? String).orEmpty()
            if (chosen.isNotEmpty()) {
                prefs.save(prefs.load().copy(preferredTtsFileName = chosen))
                requestServiceUnload()
                refreshStatus()
            }
        }
    }

    private fun rebuildVoiceChoices(voices: List<String>, selectedVoice: String) {
        if (voices == renderedVoices && voiceGroup.childCount > 0) return
        renderedVoices = voices
        voiceGroup.setOnCheckedChangeListener(null)
        voiceGroup.removeAllViews()
        var checkedId = -1
        voices.forEach { id ->
            val label = when (id.lowercase(Locale.ROOT)) {
                "yamato" -> "yamato (男性・標準)"
                "mio" -> "mio (女性・標準)"
                else -> "$id (カスタム声)"
            }
            val rb = RadioButton(this).apply {
                this.id = View.generateViewId()
                text = label
                tag = id
            }
            voiceGroup.addView(rb)
            if (id.equals(selectedVoice, ignoreCase = true)) checkedId = rb.id
        }
        if (checkedId != -1) {
            voiceGroup.check(checkedId)
        } else if (voiceGroup.childCount > 0) {
            voiceGroup.check(voiceGroup.getChildAt(0).id)
        }
        voiceGroup.setOnCheckedChangeListener { group, cid ->
            val rb = group.findViewById<RadioButton>(cid)
            val v = (rb?.tag as? String) ?: ChibiConfig.DEFAULT_VOICE_ID
            prefs.save(prefs.load().copy(voiceId = v))
            refreshStatus()
        }
    }

    private fun requestServiceUnload() {
        runCatching {
            val intent = Intent(this, ChibiSystemTtsService::class.java).apply {
                action = ChibiSystemTtsService.ACTION_UNLOAD_NOW
            }
            startService(intent)
        }
    }

    private fun startDownload(assets: List<ChibiDownloadAsset>) {
        downloadJob?.cancel()
        downloadCoreBtn.isEnabled = false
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
                renderedModelFiles = emptyList()
                refreshStatus()
            } catch (t: Throwable) {
                modelStatusView.text = "ダウンロードエラー: ${t.message ?: t::class.simpleName}"
            } finally {
                downloadProgressBar.visibility = View.GONE
                downloadCoreBtn.isEnabled = true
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
                                        val st = prefs.loadStatus()
                                        runtimeStatusView.text = "再生中 (開始まで ${ttfa}ms)\n${st.diagnostics}"
                                    }
                                }

                                override fun onDone(utteranceId: String?) {
                                    scope.launch { refreshStatus() }
                                }

                                @Deprecated("Deprecated in Java")
                                override fun onError(utteranceId: String?) {
                                    scope.launch {
                                        val st = prefs.loadStatus()
                                        runtimeStatusView.text = "再生エラー\n${st.lastError ?: st.diagnostics}"
                                    }
                                }

                                override fun onError(utteranceId: String?, errorCode: Int) {
                                    scope.launch {
                                        val st = prefs.loadStatus()
                                        runtimeStatusView.text = "再生エラー (code=$errorCode)\n${st.lastError ?: st.diagnostics}"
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
