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

# 候補モデル比較ベンチマーク (Golden 20 発話: Irodori-TTS-v5-Small-MF / Google TTS -> Seed-VC)
python3 eval-tools/scripts/benchmark_models.py --corpus eval-tools/corpus/golden_utterances.jsonl --ref-audio eval-tools/output/ref_voices/fenrir_like_v1.wav --engines irodori_v5_mf google_tts_raw google_tts_seedvc --irodori-repo /path/to/Irodori-TTS --seed-vc-repo /path/to/seed-vc
```

### 3. Phase 2: 端末 B 向けエンジン構築

#### A. Irodori-TTS ONNX + QNN HTP NPU / CPU 切替モード（日本語最優先・推奨）
```bash
# ONNX モデルパック生成（text_encoder / dit_step を INT8 量子化、dacvae_decode は FP32 維持）
python3 server-app/scripts/export_irodori_onnx.py --src-dir /path/to/irodori_onnx --out-dir server-app/output/irodori-tts-onnx --model-version v5-small-mf

# 端末 B (Galaxy S26 Ultra) へモデル配置
adb push server-app/output/irodori-tts-onnx/. /sdcard/Android/data/com.wearai.localtts.server/files/models/irodori-tts-onnx/
```
アプリ UI 上でエンジンに `irodori-tts-onnx` を選び、**`NPU Max (QNN HTP)`**（Hexagon NPU フル活用）と **`CPU Only (INT8)`** をいつでも切り替えて起動できます。

#### B. Google TTS + Seed-VC フィルタ（読み間違い最小・モデル未配置でも即試聴可）
- 端末の Android 設定（テキスト読み上げの出力）を Google 音声合成にしておけば、**モデル未配置のままでも `google-tts-vc`（Passthrough）で即座に動作**します。
- Seed-VC ONNX モデルパックを配置すると、UI 上で `Seed-VC ON / Passthrough`・`Prosody Regen (F0 OFF) / Keep F0`・`NPU Max (QNN HTP) / CPU Only` を切り替えて聴き比べできます。
```bash
python3 server-app/scripts/export_seedvc_onnx.py --src-dir /path/to/seedvc_onnx --out-dir server-app/output/google-tts-vc
adb push server-app/output/google-tts-vc/. /sdcard/Android/data/com.wearai.localtts.server/files/models/google-tts-vc/
```

#### C. Phonon TTS (`gradium/phonon-40m-ja`, 40M / 74.6 MB Q8 / ネイティブ 80ms ストリーミング)
> 注意: `gradium/phonon-40m-ja` は Hugging Face の gated モデル（CC BY-NC 4.0 / 非商用）です。
```bash
# gradium-ai/xn-ptts (libptts_ffi.so) を Android arm64-v8a 向けにビルド
./server-app/scripts/build_phonon_android.sh
./gradlew :server-app:assembleDebug -PlocalTtsEnablePhonon=true

# モデル配置（model.q8.gguf + tokenizer + config）
adb push /path/to/phonon-40m-ja/. /sdcard/Android/data/com.wearai.localtts.server/files/models/phonon-40m-ja/
```

#### D. MNN (Qwen3-TTS) ネイティブビルド
```bash
# PR #5064 含む MNN 3.6.2+ を Android arm64-v8a 向けにビルドして jniLibs へ配置
./server-app/scripts/build_mnn_android.sh
./gradlew :server-app:assembleDebug -PlocalTtsEnableMnn=true
```

### 4. Phase 3: 端末 A (`AiAssistApp`) 統合
詳細は [`client-sdk/docs/AI_ASSIST_APP_INTEGRATION.md`](client-sdk/docs/AI_ASSIST_APP_INTEGRATION.md) を参照してください。
