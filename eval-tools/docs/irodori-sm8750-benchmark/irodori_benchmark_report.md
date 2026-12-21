# Irodori-TTS 実機最速構成 徹底ベンチマークレポート（SM8750 / A502ZT）

## 最重要サマリー（採用構成・実機検証結果）

- **アプリのデフォルトには品質劣化のない「部門 A 最速構成（4-step + `fast_decoder_24k.onnx` + 8T ハイブリッド CPU + 15F 逐次デコード）」を反映済み**であり、実機（**A502ZT / Snapdragon 8 Elite `SM8750`**）での本番デフォルト起動（上書き指定ゼロ）にて **短文 TTFA `380 ms` / RTF `0.120`（従来比 約 8.7〜10 倍高速・途切れ `0`）** を確認済み。
- さらに低遅延な **2-step（部門 B：短文 `456 ms` / 中文 `829 ms`）** の音質が許容範囲かは、同梱の HTML レポート（ローカル `eval-tools/output/` の WAV 参照）で直接聴き比べ可能。

### 成果物・レポート一覧
- **最終ベンチマークレポート**: [`irodori_benchmark_report.md`](irodori_benchmark_report.md)（本ドキュメント）
- **変更・検証ウォークスルー**: [`walkthrough.md`](walkthrough.md)
- **WAV 聴き比べ HTML レポート**:
  - 4フェーズ全 30 構成＋連続 10 発話サーマル: [`report_4phase_30configs.html`](report_4phase_30configs.html)（元出力: `eval-tools/output/irodori_bench_sm8750_v2/report.html`）
  - 同一クロック 9 構成ヘッド・トゥ・ヘッド: [`report_fullclock_9configs.html`](report_fullclock_9configs.html)（元出力: `eval-tools/output/irodori_bench_sm8750_fullclock/report.html`）

---

## エグゼクティブサマリー

Snapdragon 8 Elite (`SM8750`, 8コア: Prime 2 + Perf 6) 搭載実機 **A502ZT** にて、配置済み `Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8` に対し **4フェーズ・全 39 構成（延べ約 170 発話ラン）** の自動ベンチマークを実施した。

> [!IMPORTANT]
> **結論：最大ボトルネックは 48 kHz `dacvae_decode.onnx`（全体の 84〜90%）だった。**
> 公式軽量デコーダ **`fast_decoder_24k.onnx` (43.7 MB, MIT, Aratako 公式 Fast Decoder)** の導入 ＋ **SM8750 向け 8 スレッド・サブモデル別ハイブリッド CPU 配置（INT8=MLAS / FP32=XNNPACK）** ＋ **15フレーム逐次デコード（`ov=4`）** ＋ **キャプションキャッシュ・非同期話者ロック** により、品質維持（4-step 固定）のまま **TTFA を 8.7〜10.3 倍高速化**、**RTF を `1.63〜1.67` → `0.098〜0.120`（フルクロック時・実時間の 8〜10 倍速）／`0.18〜0.22`（省電力定常時・実時間の約 5 倍速、途切れ 0）** まで改善した。

| 項目 | 現行デフォルト（ベースライン） | **部門 A 最速（品質維持 4-step・アプリ反映済）** | **部門 B 推奨最速（2-step・要試聴）** |
| :--- | :--- | :--- | :--- |
| **構成** | `dacvae_decode.onnx` (48kHz) / `QNN_HTP`→CPU 4T XNN / Batch / 4-step | **`fast_decoder_24k.onnx` (24kHz) / 8T Hybrid (MLAS+XNN) / 逐次 `win=15,ov=4` / 4-step / CapCache + AsyncSpk** | 部門 A と同一構成で **`irodoriSteps = 2`** |
| **短文 TTFA（定常 1996/1689 MHz / フル 3532/4320 MHz）** | 6,077 ms / 3,315 ms | **687 ms（8.8×高速）** / **`380 ms`（8.7×高速）** | **456 ms（13.3×高速）** |
| **中文 TTFA（定常 / フル）** | 13,585 ms / 7,067 ms | **1,313 ms（10.3×高速）** / **`804 ms`（8.8×高速）** | **829 ms（16.4×高速）** |
| **長文 TTFA（定常 / フル）** | 15,616 ms / 10,995 ms | **1,546〜1,705 ms（9.2〜10.1×高速）** | **935 ms（16.7×高速）** |
| **RTF（短 / 中 / 長）** | 1.67 / 1.63 / 1.53（冷時 0.82〜1.08） | **0.22 / 0.19 / 0.18**（フルクロック時 **`0.098〜0.120`**） | **0.16 / 0.14 / 0.12** |
| **再生途切れ (`underrun`)** | 0（一括） / 6〜25回（逐次時） | **0**（全発話・連続 10 発話すべて 0） | **0** |
| **対 48kHz 基準 Log-Mel 類似度** | 1.000（基準） | **0.956〜0.990**（非常に高忠実） | 0.568〜0.958（韻律変化あり・HTML で試聴推奨） |

---

## 1. ステージ別ボトルネック分解（なぜ遅かったか）

`IrodoriStageProfile` を追加し、6 サブモデルすべての所要時間をミリ秒単位で実測した。

### 現行デフォルト（`fc_baseline_dacvae48k_4t` / 定常 `1996/1689 MHz`）の内訳

| 発話 | 音声長 | `text_encoder` | `duration` | `context_kv` | `dit_step` (×4) | **`dacvae_decode` (48k)** | `spk_lock` | 合計 TTFA | RTF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 短文 (16字, cold1) | 4.00s | 27 ms | 4 ms | 21 ms | 758 ms (11.5%) | **5,718 ms (86.7%)** | 35 ms | 6,595 ms | 1.674 |
| 中文 (43字, warm3) | 8.36s | 38 ms | 21 ms | 38 ms | 1,590 ms (11.7%) | **11,871 ms (87.4%)** | 0 ms | 13,585 ms | 1.630 |
| 長文 (84字, warm4) | 10.24s | 82 ms | 12 ms | 42 ms | 1,598 ms (10.2%) | **13,849 ms (88.7%)** | 0 ms | 15,616 ms | 1.530 |

### 部門 A 最速構成（`fc_A_fast24k_8t_hybrid_win15o4` / 定常 `1996/1689 MHz`）の内訳

| 発話 | 音声長 | `text` | `cap` | `dur` | `ctx` | `dit` (×4) | **`fast_24k` (初回窓 / 計)** | `spk` | **TTFA** | 総時間 | **RTF** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 短文 (warm2) | 3.64s | 30 ms | 0 ms | 6 ms | 28 ms | **583 ms** | **15 ms** / 97 ms (7窓) | 0 ms | **687 ms** | 782 ms | **0.215** |
| 中文 (warm3) | 8.36s | 62 ms | 0 ms | 11 ms | 35 ms | **1,141 ms** | **24 ms** / 270 ms (14窓) | 0 ms | **1,313 ms** | 1,596 ms | **0.191** |
| 長文 (warm4) | 10.24s | 74 ms | 0 ms | 16 ms | 38 ms | **1,522 ms** | **21 ms** / 297 ms (18窓) | 0 ms | **1,705 ms** | 2,029 ms | **0.198** |
| スタイル付短文 (1回目) | 4.40s | 34 ms | 19 ms | 4 ms | 19 ms | 725 ms | **20 ms** / 133 ms (8窓) | 0 ms | **843 ms** | 978 ms | **0.222** |
| スタイル付中文 (2回目) | 7.56s | 53 ms | **0 ms (hit)** | 14 ms | 50 ms | 980 ms | **21 ms** / 233 ms (13窓) | 0 ms | **1,149 ms** | 1,403 ms | **0.186** |

### 本番デフォルト最終検証（上書きなし・フルクロック `3532/4320 MHz`）

| 発話 | 音声長 | `dit` (×4) | `fast_24k` (初回窓 / 計) | `cap` | `spk` | **TTFA** | 総時間 | **RTF** | 途切れ |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 短文 (`ja_01_ack`) | 4.00s | 313 ms | **14 ms** / 68 ms (7窓) | 0 ms | 0 ms | **380 ms** | 482 ms | **0.120** | **0** |
| 中文 (`ja_02_poster`) | 8.36s | 704 ms | **10 ms** / 120 ms (14窓) | 0 ms | 0 ms | **804 ms** | 934 ms | **0.112** | **0** |
| スタイル付短文 (1回目) | 4.40s | 304 ms | **10 ms** / 63 ms (8窓) | 12 ms | 0 ms | **382 ms** | 445 ms | **0.101** | **0** |
| スタイル付中文 (2回目) | 7.56s | 525 ms | **10 ms** / 131 ms (13窓) | **0 ms (hit)** | 0 ms | **603 ms** | 738 ms | **0.098** | **0** |

---

## 2. 因子別スクリーニング結果（何が効き、何が効かなかったか）

### 効果絶大（本番採用）
1. **`fast_decoder_24k.onnx` (43.7 MB, MIT, `Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder` ONNX版)**:
   - `dacvae_decode.onnx` (249 MB) と同一の 32 次元 latent に対するドロップイン 24 kHz デコーダ。
   - デコーダ処理時間が中文で **`11,871 ms → 104〜157 ms`（最大約 100 倍高速）**、逐次初回窓は **`10〜24 ms`**。
   - 対 48 kHz 基準音声の Log-Mel 類似度は **`0.956〜0.990`** で極めて高い忠実度を維持。
2. **SM8750 8 スレッド化（`4T → 8T`）**:
   - Snapdragon 8 Elite は低速な E-core を持たない全 8 コア高性能 Oryon 構成（2 Prime + 6 Perf）のため、従来の 4T 想定を覆して **8 スレッドまで単調に高速化**（中文 TTFA: `2T 3,339ms → 3T 2,352ms → 4T 1,917ms → 6T 1,542ms → 8T 1,429ms`）。
3. **サブモデル別ハイブリッド CPU 配置（INT8=MLAS / FP32=XNNPACK）**:
   - INT8 動的量子化 Transformer（`dit_step_int8`, `text_encoder_int8`, `speaker_encoder`）は XNNPACK を外した **ORT MLAS（ARM64 i8mm/sdot）** が最速（短文 TTFA 687ms vs 全 XNNPACK 764ms、ロードも 1.1s 短縮）。
   - FP32 モデル（`fast_decoder_24k`, `context_kv`, `duration`）は **XNNPACK** が最速（`dur <= 4T`, `ctx <= 6T`, `dec = 8T`）。
4. **15 フレーム逐次デコード（`win=15` = 0.6s, `ov=4` = 160ms）**:
   - `fast_24k` の初回窓が `10〜24 ms` で完了するため、Batch 比で **TTFA をさらに 74〜134 ms 短縮**しつつ **途切れ 0 回 (`u0 = 0`)** を達成。
5. **キャプションキャッシュ & 非同期話者ロック**:
   - スタイル指定ありの 2 発話目以降で `capMs: 12〜22ms → 0ms (hit)`。
   - 初回発話末尾の `speaker_encoder.onnx` 同期ブロック（`35〜75ms`）をバックグラウンド化しクリティカルパスから排除。

### 効果がなかった / 悪化した構成（不採用・整理済）
- **QNN GPU (`libQnnGpu.so` FP16)**: `dit_step_int8`, `dur`, `ctx`, `spk`, `fast_24k`, `dacvae_decode_qnn_fp16_f64` でセッション生成時に `ORT_FAIL` で CPU フォールバック。唯一ロードできた `dacvae_decode.onnx` も `11,850 ms` で CPU と同等。
- **QNN HTP (`libQnnHtp.so`)**:
  - `dit_step_int8.onnx` は動的量子化・動的シェイプのため実質 CPU 実行と同等（波形差 `maxDiff = 0`）。
  - 固定長 FP16 の `dacvae_decode_qnn_fp16_f64.onnx` (130.7 MB) も `9.8〜16.7s` と通常 CPU `dacvae_decode.onnx` (`5.7〜11.8s`) より遅く、`fast_24k` の 100 倍以上遅い。
  - そのため本番では静的 QDQ モデルが存在する場合のみ QNN HTP へ委譲し、動的 `dit_step_int8.onnx` では自動でハイブリッド CPU を選択するよう最適化。
- **48 kHz `dacvae_decode.onnx` での逐次デコード**: 定常クロック時のデコード自体が RTF > 1.5 のため、`win=10 / 15 / 25` いずれも **3〜25 回の音声途切れ (`u0`)** が発生。48 kHz 選択時は一括デコード（Batch）へ自動連動。
- **`allow_spinning = false` + `denormal_as_zero`**: 逆に約 6% 悪化（`1,924ms → 2,045ms`）。
- **`duration` + `context_kv` 並列実行**: 両者合計が 20〜40ms と小さく、スレッド競合で微減（`1,928ms → 1,975ms`）。

---

## 3. 部門 B（ステップ数削減）の速度・品質トレードオフ

`v4.1-Small-MF`（MeanFlow 4-step モデル）で DiT ステップ数を減らした実測結果（8T ハイブリッド + `fast_24k` + `win=15, ov=4` / 定常クロック）：

| ステップ数 | 短文 TTFA | 中文 TTFA | 長文 TTFA | RTF 帯 | 対 4-step 基準 Log-Mel 類似度 | 評価 |
| :---: | ---: | ---: | ---: | :---: | :---: | :--- |
| **4-step（部門 A）** | **687 ms**（フル `380 ms`） | **1,313 ms**（フル `804 ms`） | **1,546〜1,705 ms** | **0.18〜0.22**（フル `0.10〜0.12`） | **0.956〜0.990** | **推奨デフォルト（品質・速度最良）** |
| **3-step** | 659 ms | 1,007 ms | 1,245 ms | 0.15〜0.21 | 0.431〜0.984 | 4-step 比 15〜23% 速いが中文で韻律変動あり |
| **2-step** | **456 ms** | **829 ms** | **935 ms** | **0.12〜0.16** | 0.568〜0.958 | **超低遅延枠**・HTML で要聴き比べ判断 |
| **1-step** | 331 ms | 623 ms | 689 ms | 0.07〜0.11 | **0.036**（中文） | **非推奨（中文で音響破綻）** |

---

## 4. サーマル耐性 & 実機クロック挙動の重要知見

### 4.1 連続 10 発話サーマル耐性（Phase 4: 部門 A 最速構成、開始温度 34℃）
- 1〜10 発話目を通じて **TTFA の熱劣化ゼロ**（短文 `775 → 691 → 693 ms`、中文 `1,303 → 1,318 → 1,268 → 1,219 ms`、長文 `1,541 → 1,650 → 1,520 ms`）。
- 全 10 発話で **RTF `0.182〜0.235`・途切れ `0` 回**を維持。1 発話あたりの演算時間が短いため、`dacvae` 時代のように `CPU7` を 105℃ まで加熱させない。

### 4.2 A502ZT（ZTE）固有の画面消灯クロック制限（運用上の注意）
- `dumpsys thermalservice` と `cpufreq` により、**画面消灯（ポケット常駐）時は SoC が低温（35℃）でも `policy0 = 1.55 GHz`（定格 3.53 GHz）、`policy6 = 1.01 GHz`（定格 4.32 GHz）へ上限が制限される**ことが判明。
- 現行 48 kHz `dacvae` はこの制限下で **RTF 1.60〜1.95（実時間割れ）** に陥っていたが、新デフォルト構成（`fast_24k` + 8T ハイブリッド + `win=15, ov=4`）は **画面消灯クロック制限下でも短文 691〜729 ms / RTF 0.18〜0.22 で完全リアルタイム動作**する。

---

## 5. 次期高速化・高品質化の方向性（Colab / v5-Small）

- `fast_24k` 導入後、残余ボトルネックの **約 80% は `dit_step_int8.onnx`（4ステップ）**。
- さらなる抜本短縮（短文 200ms 台）と品質向上（v5 の自然な抑揚・感情タグ・Voice Design）を同時に狙う場合の次期候補は、**`dena-ai/Irodori-TTS-v5-Small-PDD-2step`**（ネイティブ 2-step 蒸留モデル）の Colab ONNX 化 ＋ `fast_decoder_24k.onnx`、または公開済み **`withgumi/Irodori-TTS-v5-Small-MF-ONNX-int8`** ＋ `fast_decoder_24k.onnx` の統合。
- 将来のモデル変換・実験用として [`server-app/scripts/colab_convert_irodori_onnx.py`](../../../server-app/scripts/colab_convert_irodori_onnx.py) をリポジトリに追加済み。
