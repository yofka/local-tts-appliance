package com.wearai.localtts.server.systemtts

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.provider.Settings
import android.speech.tts.TextToSpeech
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.ui.MainActivity

/**
 * Helper utilities to inspect whether this app is currently selected as Android's
 * preferred TTS engine and to jump directly into Android's Text-to-Speech settings screen.
 */
object SystemTtsSettingsHelper {

    fun getCurrentPreferredTtsEngine(context: Context): String {
        return runCatching {
            Settings.Secure.getString(context.contentResolver, "tts_default_synth").orEmpty()
        }.getOrDefault("")
    }

    fun isPreferredTtsEngine(context: Context): Boolean =
        getCurrentPreferredTtsEngine(context) == context.packageName

    fun openAndroidTtsSettings(context: Context): Result<Unit> {
        val intents = listOf(
            Intent("com.android.settings.TTS_SETTINGS"),
            Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS),
            Intent(Settings.ACTION_SETTINGS),
        )
        for (intent in intents) {
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            val launched = runCatching { context.startActivity(intent) }
            if (launched.isSuccess) return Result.success(Unit)
        }
        return Result.failure(IllegalStateException("Android のテキスト読み上げ設定画面を開けませんでした"))
    }
}

/**
 * Handles `android.speech.tts.engine.CHECK_TTS_DATA` queried by Android Settings and client apps
 * to verify which locales this TTS engine can speak.
 */
class CheckVoiceDataActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs = SystemTtsPreferences(applicationContext)
        val engineId = prefs.resolveEffectiveConfig()?.launchParams?.engineId
            ?: prefs.loadExplicitLaunchParams()?.engineId
            ?: IrodoriTtsOnnxEngine.ENGINE_ID
        val available = SystemTtsLocaleVoiceMapper.availableCheckVoiceDataLocales(engineId)
        val resultIntent = Intent().apply {
            putStringArrayListExtra(TextToSpeech.Engine.EXTRA_AVAILABLE_VOICES, available)
            putStringArrayListExtra(TextToSpeech.Engine.EXTRA_UNAVAILABLE_VOICES, ArrayList())
        }
        setResult(TextToSpeech.Engine.CHECK_VOICE_DATA_PASS, resultIntent)
        finish()
    }
}

/**
 * Handles `android.speech.tts.engine.GET_SAMPLE_TEXT` invoked when the user taps the
 * "Play" sample button inside Android's Text-to-Speech output settings screen.
 */
class GetSampleTextActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val lang = intent?.getStringExtra("language")
        val country = intent?.getStringExtra("country")
        val sampleText = SystemTtsLocaleVoiceMapper.sampleTextForLanguage(lang, country)
        val resultIntent = Intent().apply {
            putExtra(TextToSpeech.Engine.EXTRA_SAMPLE_TEXT, sampleText)
            putExtra("sampleText", sampleText)
        }
        setResult(RESULT_OK, resultIntent)
        finish()
    }
}

/**
 * Handles `android.speech.tts.engine.INSTALL_TTS_DATA` by opening our in-app Model Manager tab.
 */
class InstallVoiceDataActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val launch = Intent(this, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            putExtra(MainActivity.EXTRA_INITIAL_TAB, MainActivity.TAB_MODELS)
        }
        startActivity(launch)
        finish()
    }
}

/**
 * Entry point specified by `res/xml/tts_engine.xml` (`android:settingsActivity`) when the user
 * taps the gear icon (⚙️) next to our engine inside Android's Text-to-Speech settings.
 */
class SystemTtsSettingsActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val launch = Intent(this, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            putExtra(MainActivity.EXTRA_FROM_SYSTEM_TTS_SETTINGS, true)
        }
        startActivity(launch)
        finish()
    }
}
