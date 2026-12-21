# Walkthrough: Irodori-TTS 実機最速構成の自動探索＆本番最適化反映

## 概要
Snapdragon 8 Elite (`SM8750`) 搭載実機 **A502ZT** で Irodori-TTS (`v4.1-Small-MF-ONNX-int8`) の全 39 構成を自動ベンチマークし、ボトルネックを定量特定したうえで、**品質維持（4-step 固定）部門の最速構成**を `server-app` へ正式反映・検証した。

---

## 主な変更点

### 1. Irodori 推論エンジン最適化＆ステージプロファイラ
- [IrodoriTtsOnnxEngine.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/engine/IrodoriTtsOnnxEngine.kt)
  - **`fast_decoder_24k.onnx` 自動解決 & 固定長 FP16 デコーダ対応**: `preferDistilledDecoder = true` 時に `fast_decoder_24k.onnx` (24 kHz, 43.7 MB) を自動優先。IEEE-754 FP16 テンソル I/O および固定長窓デコード（`dacvae_decode_qnn_fp16_f64.onnx` 対応）も実装。
  - **サブモデル別ハイブリッド CPU 配置**: `OrtIrodoriInferenceBackend` で INT8 Transformer 系（`text`, `dit`, `spk`）に **ORT MLAS**、FP32 系（`dur`, `ctx`, `dec`）に **XNNPACK**（`dur <= 4T`, `ctx <= 6T`, `dec = cpuThreads`）を自動割当。さらに QNN GPU (`EngineBackend.OPENCL`) とランタイム CPU フォールバック、および動的 `dit_step_int8.onnx` に対する無意味な QNN HTP 試行の回避を実装。
  - **キャプションエンコードキャッシュ & 非同期話者ロック**: `captionEncodingCache` で同一スタイル指定の 2 発話目以降の `text_encoder` 二重実行を解消し、`autoSessionSpeaker` 抽出をバックグラウンド化してクリティカルパス遅延を 0 ms 化。
  - **構造化ステージプロファイラ (`IrodoriStageProfile`)**: 毎発話で `tok / text / cap / dur / ctx / dit / dec(1st/total/windows) / spk` を記録し、`runtimeDiagnostics` へ 1 行サマリを出力。

### 2. 起動パラメータ推奨デフォルト＆UI 更新
- [TtsEngine.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/engine/TtsEngine.kt)
  - `EngineLaunchParams.recommendedForEngine(IrodoriTtsOnnxEngine.ENGINE_ID)` を追加（`CPU / 8T / 4-step / fast_decoder_24k / streamingDecode=true / win=15 / ov=4 / cacheCaption=true / asyncSpeakerLock=true`）。
- [ModelParameterPanel.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/ui/ModelParameterPanel.kt) / [ServerDashboardScreen.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/ui/ServerDashboardScreen.kt)
  - エンジンに Irodori 選択時・デフォルト復元時に上記最速構成を適用。24 kHz 高速デコーダ選択時は逐次デコード ON (`win=15, ov=4`)、48 kHz 標準デコーダ選択時は途切れ防止のため逐次デコード OFF へ自動連動。

### 3. 診断エンドポイント＆自動ベンチマーク・変換ツール
- [TtsWebSocketServer.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/net/TtsWebSocketServer.kt) / [TtsForegroundService.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/service/TtsForegroundService.kt)
  - 非破壊で `GET /v1/diagnostics` を追加（`irodoriStageProfile`, `runtimeDiagnostics`, `thermalState`, `memoryPssMb`, `launchParamsTag`）。
- [benchmark_irodori_device.py](file:///c:/Users/yokat/StudioProjects/local-tts-app/eval-tools/scripts/benchmark_irodori_device.py)
  - ADB + WebSocket + `/v1/diagnostics` + 温度/クロック監視による 4 フェーズ + フルクロック比較オーケストレータ＆WAV 聴き比べ HTML レポート生成器。
- [colab_convert_irodori_onnx.py](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/scripts/colab_convert_irodori_onnx.py)
  - 将来の追加量子化・FP16 変換実験用 Colab スクリプト。

---

## 検証結果

### 1. 自動テスト
- `.\gradlew.bat :protocol:test :client-sdk:testDebugUnitTest :server-app:testDebugUnitTest :server-app:assembleDebug` → **BUILD SUCCESSFUL（全ユニットテスト合格）**
  - 追加テスト: [IrodoriTtsOnnxEngineTest.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/test/kotlin/com/wearai/localtts/server/IrodoriTtsOnnxEngineTest.kt)（`fast_decoder_24k.onnx` 解決・ステージプロファイラ・キャプションキャッシュ）、[EngineLaunchParamsTest.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/test/kotlin/com/wearai/localtts/server/EngineLaunchParamsTest.kt)（`recommendedForEngine` 検証）
- `python -m unittest discover -s eval-tools/tests -p "test_*.py"` → **10 tests OK**

### 2. 実機最終検証（A502ZT / SM8750 / 最終 Debug APK / 本番デフォルトのみ・上書きゼロ）
- 端末配置済みモデルに `fast_decoder_24k.onnx` (43.7 MB) を配置した状態で、上書き指定なしの本番デフォルト起動（`CPU/v4.1-mf/s4/cfg2.0/24k/win15/T8`）を検証：
  - モデルロード: **`4,109 ms`**、自動割当: `text=CPU_MLAS(8T), dur=CPU_XNN(4T), ctx=CPU_XNN(6T), dit=CPU_MLAS(8T), dec=CPU_XNN(8T), spk=CPU_MLAS(8T)` / `fast-24k (24000Hz)`
  - 短文 (`4.00s`): **TTFA `380 ms`** / 総時間 `482 ms` / **RTF `0.120`** / 途切れ `0` / `dit=313ms`, `dec=68ms (1st=14ms, 7窓)`
  - 中文 (`8.36s`): **TTFA `804 ms`** / 総時間 `934 ms` / **RTF `0.112`** / 途切れ `0` / `dit=704ms`, `dec=120ms (1st=10ms, 14窓)`
  - スタイル付短文 (`4.40s`): **TTFA `382 ms`** / **RTF `0.101`** / `cap=12ms (miss)`
  - スタイル付中文 (`7.56s`): **TTFA `603 ms`** / **RTF `0.098`** / `cap=0ms (cache hit!)`

### 3. 詳細レポート & WAV 聴き比べ
- 最終ベンチマークレポート: [irodori_benchmark_report.md](file:///C:/Users/yokat/.gemini/antigravity/brain/984abe68-b450-432a-b28a-678c62d1ea47/irodori_benchmark_report.md)
- WAV 試聴付き HTML（全 30 構成＋連続 10 発話サーマル）: [report.html](file:///c:/Users/yokat/StudioProjects/local-tts-app/eval-tools/output/irodori_bench_sm8750_v2/report.html)
- WAV 試聴付き HTML（同一クロック 9 構成ヘッド・トゥ・ヘッド）: [report.html](file:///c:/Users/yokat/StudioProjects/local-tts-app/eval-tools/output/irodori_bench_sm8750_fullclock/report.html)

---

## Phase 2: 次世代 Irodori-TTS（v5 PDD-2step C++ NDK / v5 8モデル ONNX / Colab 変換 / w-okada リモート）

承認済み計画 [irodori_next_gen_plan.md](file:///C:/Users/yokat/.gemini/antigravity/brain/984abe68-b450-432a-b28a-678c62d1ea47/irodori_next_gen_plan.md) に沿って 4 トラックすべてを実装・単体検証し、最優先トラック（Track 3A: C++ NDK `irodori-cpu`）を **A502ZT (SM8750)** 実機で現行最速 ONNX とヘッド・トゥ・ヘッド比較しました。

### 実装内容
1. **Track 3A（最優先）: `nyosegawa/irodori-cpu` Android NDK `arm64-v8a` 統合 (`irodori-cpu-native`)**
   - ビルドスクリプト: [build_irodori_cpu_android.ps1](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/scripts/build_irodori_cpu_android.ps1) / [build_irodori_cpu_android.sh](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/scripts/build_irodori_cpu_android.sh)（NDK r27 + Ninja で全 77 ファイル・`NEON`/`dotprod`/`i8mm`/`bf16` カーネルを `libirodori.a` へ静的ビルド）
   - `fast-24k.gguf` 変換ツール: [convert_fast_decoder_gguf.py](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/scripts/convert_fast_decoder_gguf.py)（Aratako 公式 Fast-Decoder `weights.pth` から公式 SHA-256 完全一致 `028131a0...48ee257` で `fast-24k.gguf` を生成）
   - JNI ブリッジ & CMake/Gradle 自動検出: [irodori_cpu_jni.cpp](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/cpp/irodori_cpu_jni.cpp) / [CMakeLists.txt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/cpp/CMakeLists.txt) / [build.gradle.kts](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/build.gradle.kts)（`JavaVM::AttachCurrentThread` によるマルチスレッド安全な PCM ストリーミング、16KB ページアライン、`IrodoriStageProfile` JSON 出力）
   - Kotlin SPI & UI / モデル管理配線: [IrodoriCpuNativeEngine.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/engine/IrodoriCpuNativeEngine.kt)、[FutureEngines.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/engine/FutureEngines.kt)、[TtsForegroundService.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/service/TtsForegroundService.kt)、[TtsWebSocketServer.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/net/TtsWebSocketServer.kt)、[ModelStorageManager.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/model/ModelStorageManager.kt)、[ModelParameterPanel.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/ui/ModelParameterPanel.kt)、[ServerDashboardScreen.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/ui/ServerDashboardScreen.kt)
2. **Track 1: `withgumi/Irodori-TTS-v5-Small-MF-ONNX-int8` 8 モデル構成 + `fast_decoder_24k.onnx` ローダー**
   - [IrodoriTtsOnnxEngine.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/engine/IrodoriTtsOnnxEngine.kt) に `IrodoriGraphLayout.V5_EIGHT_MODEL` を追加（`text_frontend` / `style_frontend` / `voice_frontend` / `speaker_encoder` / `prefix_encoder` / `duration` / `dit.int8_dyn` / `dacvae_decoder.fp32_dyn` の自動検出、BOOL/INT64 マスク・固定長パディング、デコーダのみ `fast_decoder_24k.onnx` への自動差し替え）。
   - [ModelStorageManager.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/model/ModelStorageManager.kt) でノイズ増加が報告されている `dacvae_decoder.int8_dyn.onnx` の自動ダウンロード除外と v5 準備状態判定を追加。
3. **Track 2: Google Colab GPU 向け `dena-ai/Irodori-TTS-v5-Small-PDD-2step` ONNX エクスポートスクリプト**
   - [colab_export_irodori_v5_pdd2.py](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/scripts/colab_export_irodori_v5_pdd2.py)（Track 1 の 8 モデルスキーマ + 2-head PDD `velocity` + `irodori_manifest.json` + PyTorch/ONNX 数値 SNR 検証）および [test_colab_export_v5_pdd2.py](file:///c:/Users/yokat/StudioProjects/local-tts-app/eval-tools/tests/test_colab_export_v5_pdd2.py)。
4. **Track 3B: `w-okada/irodori-tts-server` リモートオフロードエンジン (`irodori-remote-server`)**
   - [RemoteIrodoriServerEngine.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/main/kotlin/com/wearai/localtts/server/engine/RemoteIrodoriServerEngine.kt)（OkHttp WebSocket `/ws/speak` float32 LE → PCM16LE 逐次変換、`{"type":"cancel"}` バージイン、Bearer 認証、`/api/v1/voices` 取得）＋ Ktor 実モックサーバー単体テスト [RemoteIrodoriServerEngineTest.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/test/kotlin/com/wearai/localtts/server/RemoteIrodoriServerEngineTest.kt)。

### Phase 2 検証結果

#### 1. 自動テスト
- `.\gradlew.bat :protocol:test :client-sdk:testDebugUnitTest :server-app:testDebugUnitTest :server-app:assembleDebug` → **BUILD SUCCESSFUL**
  - 追加テスト: [IrodoriCpuNativeEngineTest.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/test/kotlin/com/wearai/localtts/server/IrodoriCpuNativeEngineTest.kt)、[RemoteIrodoriServerEngineTest.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/test/kotlin/com/wearai/localtts/server/RemoteIrodoriServerEngineTest.kt)、[IrodoriTtsOnnxEngineTest.kt](file:///c:/Users/yokat/StudioProjects/local-tts-app/server-app/src/test/kotlin/com/wearai/localtts/server/IrodoriTtsOnnxEngineTest.kt)（v5 8モデル構成・`fast_decoder_24k.onnx` 差し替えテスト追加）
- `python -m unittest discover -s eval-tools/tests -p "test_*.py" -v` → **14 tests OK**

#### 2. A502ZT (SM8750) 実機ヘッド・トゥ・ヘッド比較（`--phase nextgen`）
- ARM64 `i8mm` + `BF16` ハードウェアカーネルが自動有効化（`kernel=i8mm`, `fast24k=yes`, `steps=2(PDD-fixed)`, `caption=yes`, `style=yes`, `tags=yes`）。
- **定常クロック（2227 / 1958 MHz）状態のまま、フルクロック（3532 / 4320 MHz）の旧 ONNX 部門 A1 を大幅に上回る最速記録を達成**（全発話・途切れ `0`）：

| 構成 | クロック | ロード時間 | 短文 TTFA / 総時間 / RTF | 中文 TTFA / 総時間 / RTF | 長文(13s) TTFA / 総時間 / RTF | スタイル付中文 TTFA / RTF | 途切れ |
|---|---|---|---|---|---|---|---|
| 旧 ONNX 部門 A1 (`v4.1-MF 4st + fast_24k`, 8T Hybrid, 逐次15F) | 3532/4320 MHz | 4,628 ms | 417 ms / 474 ms / 0.130 | 680 ms / 810 ms / 0.097 | 830 ms / 1,012 ms / 0.099 (10.2s) | 633 ms / 0.099 | 0 |
| 旧 ONNX 部門 B1 (`v4.1-MF 2st + fast_24k`, 8T Hybrid, 逐次15F) | 2227/1958 MHz | 10,295 ms | 439 ms / 535 ms / 0.145 | 826 ms / 1,037 ms / 0.130 | 884 ms / 1,152 ms / 0.113 (10.2s) | 685 ms / 0.128 | 0 |
| **★新 C++ NDK `irodori-cpu-native`** (`v5-PDD-2step Q8_0 + fast-24k`, `int8`, **8T**) | **2227/1958 MHz** | **1,047 ms** | **239 ms / 241 ms / 0.077** | **418 ms / 427 ms / 0.072** | **839 ms / 862 ms / 0.066** | **565 ms / 0.071** | **0** |
| **★新 C++ NDK `irodori-cpu-native`** (`v5-PDD-2step Q8_0 + fast-24k`, `int8,attention=bf16`, **8T**) | **2227/1958 MHz** | **802 ms** | **234 ms / 239 ms / 0.077** | **432 ms / 440 ms / 0.074** | **826 ms / 844 ms / 0.065** | **676 ms / 0.085** | **0** |
| 新 C++ NDK (`int8`, **6T 省電力**) | 2227/1958 MHz | **692 ms** | 246 ms / 252 ms / 0.081 | 553 ms / 564 ms / 0.095 | 1,140 ms / 1,166 ms / 0.089 | 953 ms / 0.119 | 0 |
| 新 C++ NDK (`int8`, **4T**) | 2227/1958 MHz | **674 ms** | 321 ms / 328 ms / 0.105 | 815 ms / 828 ms / 0.139 | 1,577 ms / 1,606 ms / 0.123 | 1,181 ms / 0.147 | 0 |
| 新 C++ NDK (`int8`, **8T + 内蔵 48 kHz 逐次**) | 2227/1958 MHz | **781 ms** | 321 ms / 477 ms / 0.153 | 529 ms / 829 ms / 0.139 | 1,002 ms / 1,676 ms / 0.128 | 876 ms / 0.161 | 0 |

- **次世代 WAV 試聴付き HTML 比較レポート**: [report.html](file:///c:/Users/yokat/StudioProjects/local-tts-app/eval-tools/output/irodori_nextgen_sm8750/report.html)（データ: [results.json](file:///c:/Users/yokat/StudioProjects/local-tts-app/eval-tools/output/irodori_nextgen_sm8750/results.json)）
- **今後のさらなる伸びしろメモ**: 上流 `irodori-cpu` は現在 `low_memory = true` 時のみ `caption_cache_` を有効化しているため、常駐モード（`low_memory = false`）でもキャプションキャッシュを有効化すれば、スタイル付発話の `text` ステージ（現状 213–392 ms）をさらに 100–200 ms 短縮可能。
