# SpeechFreq-Yomi 300文 オンデバイス日本語 TTS 読み上げ正確性ベンチマークレポート（全 8 エンジン比較）

- **評価ベンチマーク**: `SakanaAI/speechfreq-yomi-bench`（SpeechFreq-Yomi / Sakana AI, 固定リビジョン `f21029db61e706988a1dfa13ed29bc8795670eee`）
- **評価サブセット**: 決定論的層別 300 文（重複なし 300 語・全 101 頻度ビン `bin 0..100` 網羅・`seed=20261227`）
  - 内訳: `regular` 219 / `minority_reading` 44 / `proper` 37、`bin_100_absent` 30 / `bin_00_09_rarest` 30 / `bin_10_99` 240（各デシル 26–27）、`targeted=1` 53 / `non_targeted` 247
- **自動採点プロトコル**: 公式 `SakanaAI/longtail-tts` 互換（16 kHz mono リサンプリング → `sbintuitions/kana-whisper` かな文字起こし → NFKC・ひらがな化・長音統一・`ぢ/づ` 正規化 → レーベンシュタインアライメントによるターゲット区間完全一致判定）
- **実機環境**: Android 実機（`324462473232` / A502ZT・Snapdragon 8 Elite 搭載、38.0°C バッテリーサーマルガード有効、`server-app` WebSocket 経由で実機推論）
- **実施日**: 2026-12-27〜2026-12-29（計 8 エンジン × 300 文 = **2,400 発話**・全件欠損 0・Digital Silence 0）

> **ライセンス注記（`SpeechFreq-Yomi Evaluation License v1.0`）**:
> 本レポートのベンチマーク出典は **SpeechFreq-Yomi (Sakana AI)** です。本データセットは評価・ベンチマーク・エラー分析専用であり、誤読単語や派生音声・文字起こしをモデル学習・蒸留・発音辞書（`en_katakana_words.tsv` や `automation/dictionary_helper.py` 等）へ取り込むことは禁止されています。

---

## 1. 総合比較（全 8 エンジン・300 文 / 欠損 0）

| 順位 | エンジン (`preset`) | 実機構成 / バックエンド | Overall (300文) | Regular (219) | Absent (bin 100) | Rarest (bin 0–9) | Proper (37) | Minority (44) | Targeted (53) | Spearman ρ | Span CER | Sent CER | Avg RTF | Avg TTFA | PSS (MB) |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`longtail_int8`** | `longtail-tts-mnn` 8bit CPU 4T / T=0.90 / 原文 | **95.3%** (286/300) | **98.2%** | **96.7%** (29/30) | **90.0%** | 94.6% | 81.8% | **90.6%** | **0.023** | **0.031** | **0.027** | 1.67 | 12.1 s | 2,210 |
| **2** | **`longtail_int4`** | `longtail-tts-mnn` 4bit CPU 4T / T=0.65 / 原文 | **93.3%** (280/300) | 95.9% | 90.0% (27/30) | **90.0%** | 94.6% | 79.5% | 86.8% | 0.046 | 0.037 | 0.029 | 1.38 | 10.4 s | 1,436 |
| **3** | **`google_tts_passthrough`** | Android Google TTS (`com.google.android.tts`) | **92.7%** (278/300) | 95.4% | **96.7%** (29/30) | 86.7% | **97.3%** | 75.0% | **90.6%** | -0.021 | 0.038 | 0.029 | 0.05 | 211 ms | 110 |
| **4** | **`chibi_mecari`** | `chibi-tts` int4 (4.3MB) + Google Mecari (139MB) | **92.3%** (277/300) | 95.4% | 93.3% (28/30) | **90.0%** | 91.9% | 77.3% | 84.9% | 0.109 | 0.039 | 0.030 | **0.04** | 160 ms | 132 |
| **5** | **`irodori_cpu_v5_pdd2`** | `irodori-cpu-native` v5 PDD-2step Q8 / fast24k 8T | **91.0%** (273/300) | 91.8% | 76.7% (23/30) | 80.0% | 86.5% | **90.9%** | 66.0% | 0.402 | 0.044 | 0.035 | 0.06 | 338 ms | 1,158 |
| **6** | **`qwen3_mecari`** | `qwen3-tts-mnn` 0.6B Base 4bit CPU 4T + Mecari | **82.3%** (247/300) | 83.6% | 76.7% (23/30) | 86.7% | 86.5% | 72.7% | 81.1% | **0.008** | 0.395 | 0.103 | 0.96 | 6.05 s | 684 |
| **7** | **`pokka_mini`** | `pokka-tts` Mini Q8 (91M・15言語) + Mecari AUTO | **72.7%** (218/300) | 73.1% | 63.3% (19/30) | 60.0% | 81.1% | 63.6% | 67.9% | 0.197 | 0.105 | 0.079 | 0.12 | 178 ms | 320 |
| **7** | **`phonon_40m`** | `phonon-40m-ja` Q8 (40M・80ms ストリーム・辞書なし) | **72.7%** (218/300) | 77.6% | 43.3% (13/30) | 66.7% | 59.5% | 59.1% | 32.1% | 0.335 | 0.162 | 0.067 | 0.11 | **87 ms** | 297 |

*※全 8 エンジンとも 300/300 文で Digital Silence 発生数 = **0 件**、欠損 = **0 件**。*

---

## 2. 出現頻度デシル別正答率（`bin 0–99` + `bin 100 absent`）

| 頻度帯 (`band`) | 件数 | `longtail_int8` | `longtail_int4` | `google_tts` | `chibi_mecari` | `irodori_v5` | `qwen3_mecari` | `pokka_mini` | `phonon_40m` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `bin_100_absent`（未出現語） | 30 | **96.7%** | 90.0% | **96.7%** | 93.3% | 76.7% | 76.7% | 63.3% | 43.3% |
| `bin_00_09_rarest`（最希少） | 30 | **90.0%** | **90.0%** | 86.7% | **90.0%** | 80.0% | 86.7% | 60.0% | 66.7% |
| `bin_10_19` | 26 | **100.0%** | 96.2% | 96.2% | 80.8% | 92.3% | 84.6% | 61.5% | 69.2% |
| `bin_20_29` | 27 | 96.3% | 92.6% | 96.3% | **100.0%** | 77.8% | 77.8% | 74.1% | 63.0% |
| `bin_30_39` | 27 | 88.9% | 88.9% | **96.3%** | 88.9% | 88.9% | 88.9% | 85.2% | 63.0% |
| `bin_40_49` | 26 | **100.0%** | 92.3% | **100.0%** | **100.0%** | **100.0%** | 76.9% | 84.6% | 73.1% |
| `bin_50_59` | 27 | **100.0%** | **100.0%** | 81.5% | 92.6% | **100.0%** | 77.8% | 51.9% | 85.2% |
| `bin_60_69` | 27 | 96.3% | **100.0%** | 92.6% | 92.6% | 96.3% | 81.5% | 74.1% | 85.2% |
| `bin_70_79` | 26 | 92.3% | **96.2%** | 84.6% | 88.5% | **96.2%** | 73.1% | 76.9% | 73.1% |
| `bin_80_89` | 27 | **96.3%** | **96.3%** | **96.3%** | **96.3%** | **96.3%** | 92.6% | 77.8% | 88.9% |
| `bin_90_99`（最頻出） | 27 | 92.6% | 85.2% | 92.6% | 92.6% | **100.0%** | 88.9% | 92.6% | 92.6% |

---

## 3. 主要な知見とアーキテクチャ別特性

### ① `longtail_int8` が圧倒的総合首位（95.3%）— 外部辞書ゼロで商用 Google TTS を上回る
- スマホ CPU オンデバイス実行（外部辞書ゼロ・原文漢字入力）で **95.3% (286/300)**、`regular` 語 **98.2% (215/219)**、`absent` 未出現語 **96.7% (29/30)** を達成し、商用 Android Google TTS（92.7%）を **+2.6pt** 上回りました。
- 頻度依存の劣化はほぼゼロ（Spearman ρ = `0.023`）。残る誤答 14 件のうち 8 件は文脈依存の少数派読み（`minority_reading`）でした。

### ② INT8 vs INT4 量子化トレードオフの定量化（`longtail_int8` vs `longtail_int4`）
- 4bit 量子化（`longtail_int4`）では全体 **-2.0pt（95.3% → 93.3%）**、特に未出現語 `absent` で **-6.7pt（96.7% → 90.0%）** の低下が見られました（`rarest` 90.0% と `proper` 94.6% は同点）。
- それでも 4bit 単体で Google TTS（92.7%）を上回り、メモリ（PSS `1,436 MB` vs `2,210 MB`）と平均 RTF（`1.38` vs `1.67`）では優位です。

### ③ 同一 Google Mecari 辞書を使う 3 エンジンの比較で「G2P vs 音響明瞭度」を分離
同じ Google Mecari 読み辞書（`mecari_prons_pitch.bin.xz`）を前段に持つ 3 エンジンで **約 20pt の大差** がつきました：
- **`chibi_mecari`（日本語特化 4.3 MB 音響 + Mecari）**: **92.3%** / Sent CER **0.030** / RTF **0.04** / PSS **132 MB**
- **`qwen3_mecari`（0.6B 多言語 Base 4bit + Mecari ひらがな）**: **82.3%** / Sent CER **0.103** / Span CER **0.395**
  - Spearman ρ = `0.008` と Mecari のおかげで頻度依存劣化自体は完全解消したものの、ひらがな長文入力時の自己回帰反復・EOS 揺らぎ（一部 20 秒超の長尺化）や音素崩壊が **-10.0pt** の差を生みました。同じ Qwen3-TTS 系譜でも難読語特化学習＋原文漢字入力の `longtail_int4`（93.3%）/ `longtail_int8`（95.3%）が **+11〜13pt** 圧勝する結果です。
- **`pokka_mini`（91M・15 言語モデル + Mecari アクセントカナ）**: **72.7%** / Sent CER **0.079** / RTF **0.12** / TTFA **178 ms**
  - 辞書は同じため、`-19.6pt` の差は多言語コンパクト音響モデル側の発音明瞭度・音素忠実度に起因することが明確に確認できました。

### ④ 辞書なし End-to-End モデルの規模スケーリング（`phonon_40m` vs `irodori_v5` vs `longtail`）
- **`phonon_40m`（40M・辞書なし）**: **全エンジン最速 TTFA 87 ms**・RTF 0.11 と超低遅延の王者ですが、容量限界により `absent` **43.3%** / `targeted` **32.1%** / 全体 **72.7%** まで大きく低下（ρ = `0.335`）。最頻出帯 `bin 90–99` では **92.6%** 出るため、平易な会話・相槌の超低遅延用途向け。
- **`irodori_cpu_v5_pdd2`（1.3B DiT Q8・辞書なし）**: 文脈読み **`minority_reading` で 90.9%（全 8 エンジン断トツ 1 位）**、中高頻度帯 `bin 40–99` は 96〜100% かつ RTF 0.06 の爆速。一方 `absent`（76.7%）と `rarest`（80.0%）で頻度依存劣化（ρ = `0.402`）が明確に出ます。
- **`longtail_int8`（1.7B・難読語特化・辞書なし）**: 規模＋ルビ誘導合成データ訓練により、頻度依存を ρ = `0.023` まで潰し込みつつ **95.3%** を達成。

### ⑤ `local-tts-app` での推奨使い分け
| 用途 | 推奨エンジン | 理由 |
| :--- | :--- | :--- |
| **難読漢字・記事/長文読み上げ（正確性最優先）** | `longtail_int8`（省メモリ時は `longtail_int4`） | 辞書なしで 95.3%・未出現語 96.7%。非リアルタイムの事前生成や長文朗読に最適 |
| **完全オフライン・超低遅延対話（読み安定重視）** | `chibi_mecari` | 132 MB / RTF 0.04 / TTFA 160 ms で 92.3%（コスパ最強） |
| **高音質・表現力・感情タグ付き対話** | `irodori_cpu_v5_pdd2` | RTF 0.06・文脈読み 90.9%（中高頻度帯は 96〜100%） |
| **固有名詞重視の超高速ベースライン** | `google_tts_passthrough`（+ Seed-VC） | 固有名詞 97.3%・RTF 0.05 |
| **超低遅延ストリーミング相槌・短文応答** | `phonon_40m` | 全エンジン最速 TTFA **87 ms**・最頻出帯 92.6%（難読語を含む長文は上位エンジンへルーティング推奨） |

---

## 4. 再現コマンド

```powershell
# 1. 300文サブセット生成（固定シード・固定HFリビジョン）
python eval-tools/scripts/benchmark_speechfreq_yomi.py prepare

# 2. 実機合成（例: longtail_int8 / chibi_mecari / irodori_cpu_v5_pdd2 / qwen3_mecari / pokka_mini / phonon_40m）
python eval-tools/scripts/benchmark_speechfreq_yomi.py synthesize `
  --preset longtail_int8 --timeout-sec 120 --max-temp-c 38.0 `
  --out-dir eval-tools/output/speechfreq_yomi_runs/summit_300/longtail_int8

# 3. Kana-Whisper かな文字起こし（uv 経由）
uv run --python 3.12 --with torch --with transformers==4.57.3 --with librosa --with soundfile --with huggingface-hub `
  python eval-tools/scripts/benchmark_speechfreq_yomi.py asr `
  --out-dir eval-tools/output/speechfreq_yomi_runs/summit_300/longtail_int8 --device cpu --batch-size 8

# 4. 採点 & 8 エンジン横並び比較レポート生成
python eval-tools/scripts/benchmark_speechfreq_yomi.py score `
  --out-dir eval-tools/output/speechfreq_yomi_runs/summit_300/longtail_int8
python eval-tools/scripts/benchmark_speechfreq_yomi.py compare `
  --runs-dir eval-tools/output/speechfreq_yomi_runs/summit_300 `
  --out-dir eval-tools/output/speechfreq_yomi_runs/summit_300/comparison_8engines
```
