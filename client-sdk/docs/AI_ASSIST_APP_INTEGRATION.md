# `WearableAgent` (`AiAssistApp`) 組み込みガイド

本書は Galaxy S26 Ultra (端末 A) で稼働する `WearableAgent` / `AiAssistApp` に `:client-sdk` を統合し、USB-C 直結した Galaxy S26 Ultra (端末 B: `LocalTtsServer`) で完全ローカル・高品質なマルチリンガル音声合成を行うための手順です。

## 1. Gradle へのモジュール組み込み

`AiAssistApp` の `settings.gradle.kts` に複合ビルド (`includeBuild`) または AAR 依存を追加します。

```kotlin
// AiAssistApp/settings.gradle.kts
includeBuild("../local-tts-appliance") {
    dependencySubstitution {
        substitute(module("com.wearai.localtts:client-sdk")).using(project(":client-sdk"))
    }
}
```

```kotlin
// AiAssistApp/app/build.gradle.kts
dependencies {
    implementation("com.wearai.localtts:client-sdk")
}
```

## 2. USB 明示バインド + Wi-Fi フォールバック初期化

`UsbNetworkBinder` はプロセス全体のデフォルト経路を変更せず、**TTS 専用 `OkHttpClient` のソケットだけを USB ネットワーク (`TRANSPORT_ETHERNET`) にバインド**します。これにより、端末 A のクラウド Gemini / 検索通信（Wi-Fi / 5G）と USB 経由 TTS 通信が競合しません。

```kotlin
val usbBinder = UsbNetworkBinder(
    context = applicationContext,
    serverPort = TtsProtocolConstants.DEFAULT_PORT,
    wifiFallbackHost = "192.168.137.1", // 任意: 展示会以外のWi-Fi携行時フォールバック
)
usbBinder.startMonitoring()

val audioPlayer = PcmAudioTrackPlayer(preRollMs = 100)
val ttsClient = LocalTtsClient(audioSink = audioPlayer)

// エンドポイント変化（USB 挿抜 / Wi-Fi 切替）に応じて自動接続
lifecycleScope.launch {
    usbBinder.endpoint.collectLatest { ep ->
        if (ep.host.isNotBlank()) {
            val okHttp = usbBinder.buildOkHttpClient(ep)
            runCatching { ttsClient.connect(ep.wsUrl, okHttp) }
        }
    }
}
```

## 3. Gemma 4 E2B ストリームからの発話 & バージイン中断

Gemma 4 のトークン `Flow<String>` を直接 `speakStreaming()` に渡すだけで、句読点単位のチャンク分割 → WebSocket 送信 → PCM ストリーミング再生まで完了します。

```kotlin
// 発話開始
val speechJob = lifecycleScope.launch {
    ttsClient.speakStreaming(
        tokenFlow = gemma4TokenFlow,
        language = "auto",
        voiceId = "default",
        styleInstruct = "calm, warm, conversational",
    )
}

// ユーザー発話検知 (VAD / Barge-in) 時の即時中断
suspend fun onUserBargeIn() {
    ttsClient.cancelCurrentSpeech(reason = "vad_barge_in")
    speechJob.cancel()
}
```

## 4. Fenrir らしい自然な口調を引き出す Gemma 4 システムプロンプト指針

音声モデル単体だけでなく、端末 A の Gemma 4 出力を「話し言葉」に寄せることで Gemini Live に近い会話感が出ます：
- 箇条書き（`-`, `*`）・見出し（`#`）・絵文字・URL を出力しない
- 1 文を短く保ち、相槌（「なるほど」「あ、そちらですね」）を自然に入れる
- 英語の専門用語はそのまま出力してよい（`Qwen3-TTS` / `ZONOS3-Mini` がコードスイッチングを自然に発音する）

## 5. フェイルセーフ（フォールバック階層）

`AiAssistApp` の既存 `TtsProvider` 抽象層では以下の優先順位を推奨します：
1. **Primary**: `LocalTtsClient` (USB-C 直結 → 自動 Wi-Fi フォールバック)
2. **Secondary**: クラウド TTS（オンライン時のみ）
3. **Emergency**: Android 標準 `TextToSpeech`（端末 B バッテリー切れ・未接続時）
