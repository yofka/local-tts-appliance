# Local TTS Appliance (Dual Galaxy S26 Ultra)

Galaxy S26 Ultra 2台を USB-C 直結（USB テザリング RNDIS/NCM、または同一プロトコルでのローカル Wi-Fi フォールバック）し、**WearableAgent (`AiAssistApp`)** 向けに完全オフライン・低遅延・高品質マルチリンガル音声合成を提供するシステムです。

## モジュール構成

| モジュール | 役割 | フェーズ |
| :--- | :--- | :--- |
| [`eval-tools/`](eval-tools/) | PC 音質比較ハーネス、Golden 発話コーパス、Fenrir 風オリジナルリファレンス音声生成、USB テザリング実機疎通検証スクリプト | Phase 1 |
| [`protocol/`](protocol/) | 端末 A・B 共通の Pure Kotlin ワイヤプロトコル（JSON 制御メッセージ + 24-byte ヘッダ付き Raw PCM16LE バイナリフレーム） | Phase 2 / 3 共通 |
| [`server-app/`](server-app/) | **端末 B 専用 Android TTS サーバ APK**（Ktor CIO WebSocket/REST サーバ、Foreground Service + Partial WakeLock、プラガブル `TtsEngine` SPI、`Qwen3TtsMnnEngine` JNI/C++ ブリッジ + `MockPcmTtsEngine`、Compose 診断 UI） | Phase 2 |
| [`client-sdk/`](client-sdk/) | **端末 A (`WearableAgent` / `AiAssistApp`) 組み込み用 Android SDK**（`UsbNetworkBinder` による `TRANSPORT_ETHERNET` 明示ソケットバインド、`StreamingClauseChunker`、`LocalTtsClient`、`PcmAudioTrackPlayer`、バージイン中断） | Phase 3 |

## クイックスタート

### 1. テスト & APK ビルド
```bash
./gradlew :protocol:test :client-sdk:testDebugUnitTest :server-app:testDebugUnitTest :server-app:assembleDebug
python3 -m unittest discover -s eval-tools/tests -p "test_*.py"
```

### 2. Phase 1: 実機 USB テザリング疎通 & PC 音声評価
```bash
# USB-C 直結 2 台の疎通・ルーティング検証
./eval-tools/scripts/verify_usb_link.sh <SERIAL_A> <SERIAL_B>

# オリジナル Fenrir 風リファレンス音声生成 (要 Qwen3-TTS VoiceDesign 環境)
python3 eval-tools/scripts/generate_reference_voice.py --out-dir eval-tools/output/ref_voices

# 候補モデル比較ベンチマーク (Golden 20 発話)
python3 eval-tools/scripts/benchmark_models.py --corpus eval-tools/corpus/golden_utterances.jsonl --ref-audio eval-tools/output/ref_voices/fenrir_like_v1.wav
```

### 3. Phase 2: 端末 B 向け MNN (Qwen3-TTS) ネイティブビルド
```bash
# PR #5064 含む MNN 3.6.2+ を Android arm64-v8a 向けにビルドして jniLibs へ配置
./server-app/scripts/build_mnn_android.sh
./gradlew :server-app:assembleDebug -PlocalTtsEnableMnn=true
```

### 4. Phase 3: 端末 A (`AiAssistApp`) 統合
詳細は [`client-sdk/docs/AI_ASSIST_APP_INTEGRATION.md`](client-sdk/docs/AI_ASSIST_APP_INTEGRATION.md) を参照してください。
