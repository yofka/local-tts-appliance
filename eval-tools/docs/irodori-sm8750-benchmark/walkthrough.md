# Walkthrough: Irodori-TTS 実機最速構成の自動探索＆本番最適化反映

## 概要
Snapdragon 8 Elite (`SM8750`) 搭載実機 **A502ZT** で Irodori-TTS (`v4.1-Small-MF-ONNX-int8`) の全 39 構成を自動ベンチマークし、ボトルネックを定量特定したうえで、**品質維持（4-step 固定）部門の最速構成**（4-step + `fast_decoder_24k.onnx` + 8T ハイブリッド CPU + 15F 逐次デコード）を `server-app` へ正式反映・検証した。

---

## 主な変更点

### 1. Irodori 推論エンジン最適化＆ステージプロファイラ
- [`server-app/src/main/kotlin/com/wearai/localtts/server/engine/IrodoriTtsOnnxEngine.kt`](../../../server-app/src/main/kotlin/com/wearai/localtts/server/engine/IrodoriTtsOnnxEngine.kt)
  - **`fast_decoder_24k.onnx` 自動解決 & 固定長 FP16 デコーダ対応**: `preferDistilledDecoder = true` 時に `fast_decoder_24k.onnx` (24 kHz, 43.7 MB, Aratako 公式 Fast Decoder) を自動優先。IEEE-754 FP16 テンソル I/O および固定長窓デコード（`dacvae_decode_qnn_fp16_f64.onnx` 対応）も実装。
  - **サブモデル別ハイブリッド CPU 配置**: `OrtIrodoriInferenceBackend` で INT8 Transformer 系（`text`, `dit`, `spk`）に **ORT MLAS**、FP32 系（`dur`, `ctx`, `dec`）に **XNNPACK**（`dur <= 4T`, `ctx <= 6T`, `dec = cpuThreads`）を自動割当。さらに QNN GPU (`EngineBackend.OPENCL`) とランタイム CPU フォールバック、および動的 `dit_step_int8.onnx` に対する無意味な QNN HTP 試行の回避を実装。
  - **キャプションエンコードキャッシュ & 非同期話者ロック**: `captionEncodingCache` で同一スタイル指定の 2 発話目以降の `text_encoder` 二重実行を解消し、`autoSessionSpeaker` 抽出をバックグラウンド化してクリティカルパス遅延を 0 ms 化。
  - **構造化ステージプロファイラ (`IrodoriStageProfile`)**: 毎発話で `tok / text / cap / dur / ctx / dit / dec(1st/total/windows) / spk` を記録し、`runtimeDiagnostics` へ 1 行サマリを出力。

### 2. 起動パラメータ推奨デフォルト＆UI 更新
- [`server-app/src/main/kotlin/com/wearai/localtts/server/engine/TtsEngine.kt`](../../../server-app/src/main/kotlin/com/wearai/localtts/server/engine/TtsEngine.kt)
  - `EngineLaunchParams.recommendedForEngine(IrodoriTtsOnnxEngine.ENGINE_ID)` を追加（`CPU / 8T / 4-step / fast_decoder_24k / streamingDecode=true / win=15 / ov=4 / cacheCaption=true / asyncSpeakerLock=true`）。
- [`server-app/src/main/kotlin/com/wearai/localtts/server/ui/ModelParameterPanel.kt`](../../../server-app/src/main/kotlin/com/wearai/localtts/server/ui/ModelParameterPanel.kt) / [`ServerDashboardScreen.kt`](../../../server-app/src/main/kotlin/com/wearai/localtts/server/ui/ServerDashboardScreen.kt)
  - エンジンに Irodori 選択時・デフォルト復元時に上記最速構成を適用。24 kHz 高速デコーダ選択時は逐次デコード ON (`win=15, ov=4`)、48 kHz 標準デコーダ選択時は途切れ防止のため逐次デコード OFF へ自動連動。

### 3. 診断エンドポイント＆自動ベンチマーク・変換ツール
- [`server-app/src/main/kotlin/com/wearai/localtts/server/net/TtsWebSocketServer.kt`](../../../server-app/src/main/kotlin/com/wearai/localtts/server/net/TtsWebSocketServer.kt) / [`TtsForegroundService.kt`](../../../server-app/src/main/kotlin/com/wearai/localtts/server/service/TtsForegroundService.kt)
  - 非破壊で `GET /v1/diagnostics` を追加（`irodoriStageProfile`, `runtimeDiagnostics`, `thermalState`, `memoryPssMb`, `launchParamsTag`）。
- [`eval-tools/scripts/benchmark_irodori_device.py`](../../scripts/benchmark_irodori_device.py)
  - ADB + WebSocket + `/v1/diagnostics` + 温度/クロック監視による 4 フェーズ + フルクロック比較オーケストレータ＆WAV 聴き比べ HTML レポート生成器。
- [`server-app/scripts/colab_convert_irodori_onnx.py`](../../../server-app/scripts/colab_convert_irodori_onnx.py)
  - 将来の追加量子化・FP16 変換実験用 Colab スクリプト。

---

## 検証結果

### 1. 自動テスト
- `.\gradlew.bat :protocol:test :client-sdk:testDebugUnitTest :server-app:testDebugUnitTest :server-app:assembleDebug` → **BUILD SUCCESSFUL（全 53 ユニットテスト合格）**
  - 追加テスト: [`IrodoriTtsOnnxEngineTest.kt`](../../../server-app/src/test/kotlin/com/wearai/localtts/server/IrodoriTtsOnnxEngineTest.kt)（`fast_decoder_24k.onnx` 解決・ステージプロファイラ・キャプションキャッシュ）、[`EngineLaunchParamsTest.kt`](../../../server-app/src/test/kotlin/com/wearai/localtts/server/EngineLaunchParamsTest.kt)（`recommendedForEngine` 検証）
- `python -m unittest discover -s eval-tools/tests -p "test_*.py"` → **10 tests OK**

### 2. 実機最終検証（A502ZT / SM8750 / 最終 Debug APK / 本番デフォルトのみ・上書きゼロ）
- 端末配置済みモデルに `fast_decoder_24k.onnx` (43.7 MB) を配置した状態で、上書き指定なしの本番デフォルト起動（`CPU/v4.1-mf/s4/cfg2.0/24k/win15/T8`）を検証：
  - モデルロード: **`4,109 ms`**、自動割当: `text=CPU_MLAS(8T), dur=CPU_XNN(4T), ctx=CPU_XNN(6T), dit=CPU_MLAS(8T), dec=CPU_XNN(8T), spk=CPU_MLAS(8T)` / `fast-24k (24000Hz)`
  - 短文 (`4.00s`): **TTFA `380 ms`** / 総時間 `482 ms` / **RTF `0.120`** / 途切れ `0` / `dit=313ms`, `dec=68ms (1st=14ms, 7窓)`
  - 中文 (`8.36s`): **TTFA `804 ms`** / 総時間 `934 ms` / **RTF `0.112`** / 途切れ `0` / `dit=704ms`, `dec=120ms (1st=10ms, 14窓)`
  - スタイル付短文 (`4.40s`): **TTFA `382 ms`** / **RTF `0.101`** / `cap=12ms (miss)`
  - スタイル付中文 (`7.56s`): **TTFA `603 ms`** / **RTF `0.098`** / `cap=0ms (cache hit!)`

### 3. 詳細レポート & WAV 聴き比べ
- 最終ベンチマークレポート: [`irodori_benchmark_report.md`](irodori_benchmark_report.md)
- WAV 試聴付き HTML（全 30 構成＋連続 10 発話サーマル）: [`report_4phase_30configs.html`](report_4phase_30configs.html)
- WAV 試聴付き HTML（同一クロック 9 構成ヘッド・トゥ・ヘッド）: [`report_fullclock_9configs.html`](report_fullclock_9configs.html)
