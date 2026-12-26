# Local TTS App

Snapdragon 8 Elite 搭載 Android 端末（例：Galaxy S25/26 Ultra など）上で、**TTSを利用するアプリ**向けに完全オフライン・低遅延・高品質マルチリンガル音声合成を提供するアプリです。
TTSを利用するアプリは、同じ端末上（Android 標準 TTS 連携・ローカル接続）でも、ネットワーク経由（USB-C 直結による USB テザリング RNDIS/NCM、または同一プロトコルでのローカル Wi-Fi フォールバックを含む）でも利用できます。

## モジュール構成

| モジュール | 役割 | フェーズ |
| :--- | :--- | :--- |
| [`eval-tools/`](eval-tools/) | PC 音質比較ハーネス、Golden 発話コーパス、Fenrir 風オリジナルリファレンス音声生成、SM8750 実機ベンチマークレポート、USB テザリング実機疎通検証スクリプト | Phase 1 |
| [`protocol/`](protocol/) | サーバ・クライアント共通の Pure Kotlin ワイヤプロトコル（JSON 制御メッセージ + 24-byte ヘッダ付き Raw PCM16LE バイナリフレーム + チャンク単位タイミング計測） | Phase 2 / 3 共通 |
| [`server-app/`](server-app/) | **Android TTS サーバ APK**（Android 標準 `TextToSpeechService` 連携、Ktor CIO WebSocket/REST サーバ、Foreground Service + Partial WakeLock、多エンジン `TtsEngine` SPI、多言語ルーティング、ライブ計測＆日本語 Compose UI、オフライン HTML マニュアル） | Phase 2 |
| [`client-sdk/`](client-sdk/) | **TTSを利用するアプリ組み込み用 Android SDK**（同一端末／ネットワーク接続、`UsbNetworkBinder` による `TRANSPORT_ETHERNET` 明示ソケットバインド、`StreamingClauseChunker`、`LocalTtsClient`、`PcmAudioTrackPlayer`、バージイン中断） | Phase 3 |
| [`chibi-tts-app/`](chibi-tts-app/) | **独立超軽量 Android システム TTS APK**（ARM64 ネイティブ Rust JNI / V8 Wasm / Google Mecari 切替対応、`:ui` プロセス分離・V8 自動解放・カスタム GGUF 話者追加） | Standalone |

## アーキテクチャ・機能ブロック一覧（7コミット構成）

本リポジトリの拡張機能は、以下の 7 つの機能ブロックで構成されています。

| # | 機能ブロック | 主な内容 |
| :-: | :--- | :--- |
| 1 | **Build & CI** (`build,ci`) | マルチエンジン NDK/CMake ビルド構成、依存ライブラリ（ONNX Runtime QNN / ML Kit Language ID / AndroidX JavaScriptEngine）、ネイティブビルド・変換スクリプト群（`server-app/scripts/`）、GitHub Actions Debug APK ビルド＆PR チェックワークフロー（PR 時はリリース公開スキップ） |
| 2 | **Protocol / Client SDK / Eval Tools** (`protocol`, `client-sdk`, `eval-tools`) | チャンク単位の生成・送信タイミング計測（`ChunkTimingRecord`）、短文過分割防止＆AudioTrack 調整、SM8750 実機ベンチマークハーネス＆比較レポート、汎用クライアント統合ガイド（[`CLIENT_INTEGRATION.md`](client-sdk/docs/CLIENT_INTEGRATION.md)） |
| 3 | **多エンジン TTS バックエンド & JNI** (`engines`) | 以下のオフライン TTS エンジンと JNI ブリッジ、日本語テキスト正規化（日付優先スラッシュ正規化等）、英語→カタカナ変換辞書（`en_katakana_words.tsv`）を搭載：<br>• **Irodori-TTS**（ONNX v4.1/v5 + QNN/CPU、C++ NDK v5 PDD-2step、w-okada リモート）<br>• **Google TTS + Seed-VC v2 ONNX**（Passthrough / NPU・CPU 声質変換）<br>• **Gradium Phonon 40M**（`libptts_ffi.so` Q8、80ms ストリーミング）<br>• **NeuTTS Mini 1**（ARM64 ggml CPU、48ms TTFA・9言語・`.mtv` クローン）<br>• **LFM3-Audio-2B**（`llama.cpp` + `libmtmd` CPU/Adreno OpenCL・18言語）<br>• **chibi-tts**（V8 Wasm SIMD、`chibi-yomi` / Google Mecari 切替）<br>• **Qwen3-TTS (MNN)**（4bit / 8bit 量子化切替） |
| 4 | **多言語ルーティング（日・英・西）** (`routing`) | 日本語（主）エンジン（Irodori / chibi-tts 等）と英語・スペイン語エンジン（NeuTTS / LFM3 / Google TTS / Qwen3）の自由な組み合わせに対応。**ロード方式**（起動時同時ロード / 初回遅延ロード）と**自動言語判別**（リクエスト `language` 優先＋未指定/`auto` 時は案A: 純Kotlin判別 / 案B: ML Kit Language ID を選択可能）を備え、出力は 24 kHz PCM へ自動統一 |
| 5 | **Android 標準 TTS & サーバー基盤** (`server`, `systemtts`) | Android OS の「優先するエンジン」として登録できる `LocalTtsSystemService` と `SharedTtsEngineHost`（稼働中 WebSocket サーバーのエンジンを共有し、停止時はオンデマンド常駐・メモリ圧迫時自動解放）。モデルダウンローダ（HF/ZIP/URL）、話者カタログ管理、ライブ CPU/RAM/発熱/電力リソースモニターを搭載 |
| 6 | **日本語ダッシュボード UI & オフラインマニュアル** (`ui`, `docs`) | 折りたたみ 2 画面対応 UI、モデル別パラメータ＆ベンチマーク推奨プリセット、音声履歴＋波形ミニプレイヤー＋A/B 比較＋WAV 出力、階段状ガントチャートによるタイムライン検証画面、**メイン画面（生成タブ）のカード目次ボトムシート＆追従ピル**、完全オフライン HTML マニュアル（現在地バー・目次ボトムシート・動作シミュレータ・`GET /docs/multilingual-routing` 配信） |
| 7 | **独立超軽量モジュール `chibi-tts-app`** (`chibi-tts-app`) | `server-app` とは独立して単体インストールできる最小構成の日本語 Android システム TTS アプリ。ARM64 ネイティブ Rust JNI（0 MB V8 / 47.6 MB PSS）・V8 Wasm・Google Mecari を UI チップで切替可能 |

## クイックスタート

### 1. テスト & APK ビルド
```bash
./gradlew :protocol:test :client-sdk:testDebugUnitTest :server-app:testDebugUnitTest :chibi-tts-app:testDebugUnitTest :server-app:assembleDebug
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

### 3. Phase 2: Android 端末向けエンジン構築

#### A. Irodori-TTS（ONNX / C++ NDK v5 PDD-2step）
```bash
# ONNX モデルパック生成（text_encoder / dit_step を INT8 量子化、dacvae_decode は FP32 維持）
python3 server-app/scripts/export_irodori_onnx.py --src-dir /path/to/irodori_onnx --out-dir server-app/output/irodori-tts-onnx --model-version v5-small-mf

# Android 端末へモデル配置
adb push server-app/output/irodori-tts-onnx/. /sdcard/Android/data/com.wearai.localtts.server/files/models/irodori-tts-onnx/
```
アプリ UI 上の「モデル」タブからも Hugging Face / ZIP URL で直接ダウンロードでき、ONNX 版・C++ NDK (`irodori-cpu-native`) 版ともにベンチマーク推奨プリセットをワンタップ切替できます。

#### B. Google TTS + Seed-VC フィルタ（読み間違い最小・モデル未配置でも即試聴可）
- 端末の Android 設定（テキスト読み上げの出力）を Google 音声合成にしておけば、**モデル未配置のままでも `google-tts-vc`（Passthrough）で即座に動作**します。
- Seed-VC ONNX モデルパックを配置すると、UI 上で `Seed-VC ON / Passthrough`・`CFG モード`・`NPU Max (QNN HTP) / CPU Only` を切り替えて聴き比べできます。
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

#### D. NeuTTS Mini 1 / LFM3-Audio-2B / chibi-tts / Qwen3-TTS (MNN)
- **NeuTTS Mini 1** (`neuphonic/neutts-mini-1`, 9言語): `server-app/scripts/build_neutts_android.ps1` でネイティブライブラリをビルドし、アプリ内モデル管理から取得可能。
- **LFM3-Audio-2B** (`LiquidAI/LFM3-Audio-2B-GGUF`, 18言語): `server-app/scripts/build_llamacpp_android.ps1` で `llama.cpp` + `libmtmd`（CPU / Adreno OpenCL）をビルド。
- **chibi-tts** (`chibi-yomi` / Google Mecari): 組み込み Wasm ランタイムにより追加ネイティブビルド不要で動作。
- **Qwen3-TTS (MNN)**: `server-app/scripts/build_mnn_android.ps1`（または `.sh`）と `export_qwen3_tts_mnn.ps1` で 4bit / 8bit モデルを配置。

### 4. Phase 3: TTSを利用するアプリへの統合
詳細は [`client-sdk/docs/CLIENT_INTEGRATION.md`](client-sdk/docs/CLIENT_INTEGRATION.md) を参照してください。
