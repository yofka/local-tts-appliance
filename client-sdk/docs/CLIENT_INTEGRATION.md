# TTSを利用するアプリ 組み込みガイド

本書は、**TTSを利用するアプリ**に `:client-sdk` を統合し、Snapdragon 8 Elite 搭載 Android 端末（例：Galaxy S25/26 Ultra など）上で稼働する `LocalTtsServer` を使って完全オフライン・低遅延・高品質なマルチリンガル音声合成を行うための手順です。
TTSを利用するアプリは、同じ端末上（ループバック接続や Android 標準 TTS 連携）でも、ネットワーク経由（USB-C 直結による USB テザリング RNDIS/NCM、または同一プロトコルでのローカル Wi-Fi フォールバックを含む）でも接続できます。

## 1. Gradle へのモジュール組み込み

TTSを利用するアプリの `settings.gradle.kts` に複合ビルド (`includeBuild`) または AAR 依存を追加します。

```kotlin
// your-app/settings.gradle.kts
includeBuild("../local-tts-app") {
    dependencySubstitution {
        substitute(module("com.wearai.localtts:client-sdk")).using(project(":client-sdk"))
    }
}
```

```kotlin
// your-app/app/build.gradle.kts
dependencies {
    implementation("com.wearai.localtts:client-sdk")
}
```

## 2. USB 明示バインド + Wi-Fi / 同一端末ループバック接続の初期化

同一端末上で接続する場合は `ws://127.0.0.1:8765/v1/tts/stream` へそのまま接続できます。
別端末へ USB-C 直結や Wi-Fi 経由で接続する場合、`UsbNetworkBinder` はプロセス全体のデフォルト経路を変更せず、**TTS 専用 `OkHttpClient` のソケットだけを USB ネットワーク (`TRANSPORT_ETHERNET`) にバインド**します。これにより、クライアント側のクラウド通信（Wi-Fi / 5G）と USB 経由 TTS 通信が競合しません。

```kotlin
val usbBinder = UsbNetworkBinder(
    context = applicationContext,
    serverPort = TtsProtocolConstants.DEFAULT_PORT,
    wifiFallbackHost = "192.168.137.1", // 任意: ローカル Wi-Fi / 同一端末 (127.0.0.1) フォールバック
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

## 3. LLM ストリームからの発話 & バージイン中断

LLM のトークン `Flow<String>` を直接 `speakStreaming()` に渡すだけで、句読点単位のチャンク分割 → WebSocket 送信 → PCM ストリーミング再生まで完了します。

```kotlin
// 発話開始
val speechJob = lifecycleScope.launch {
    ttsClient.speakStreaming(
        tokenFlow = llmTokenFlow,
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

## 4. 自然な口調を引き出すシステムプロンプト指針

音声モデル単体だけでなく、TTSを利用するアプリ側のテキスト生成出力を「話し言葉」に寄せることで自然な会話感が出ます：
- 箇条書き（`-`, `*`）・見出し（`#`）・絵文字・URL を出力しない
- 1 文を短く保ち、相槌（「なるほど」「あ、そちらですね」）を自然に入れる
- 英語の専門用語はそのまま出力してよい（多言語モデルや多言語ルーティング構成で自然に発音可能）

## 5. フェイルセーフ（フォールバック階層）

TTSを利用するアプリの TTS 抽象層では以下の優先順位を推奨します：
1. **Primary**: `LocalTtsClient`（同一端末ループバック / USB-C 直結 → 自動 Wi-Fi フォールバック）
2. **Secondary**: クラウド TTS（オンライン時のみ）
3. **Emergency**: Android 標準 `TextToSpeech`（サーバ未起動・未接続時）
