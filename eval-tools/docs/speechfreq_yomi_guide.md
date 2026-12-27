# SpeechFreq-Yomi 300文 オンデバイス日本語読み正確性評価ガイド

`SakanaAI/speechfreq-yomi-bench`（全 15,150 文 / 101 頻度ビン）から**決定論的に層別抽出した 300 文**を使い、`server-app` 上の各種オンデバイス日本語 TTS エンジンの読み上げ正確性を定量比較するためのハーネスです。

## 300 文層別サブセットの構成

`prepare` コマンドは Hugging Face の固定リビジョン（`f21029db61e706988a1dfa13ed29bc8795670eee`）を `.gitignore` 対象の `eval-tools/output/speechfreq_yomi_cache/` に取得し、シード固定（`20261227`）で以下を満たす **300 文（重複なし 300 語）** を構築します。

- **全 101 ビン（`bin 0..100`）を 100% カバー**
  - `bin 100`（ポッドキャスト未出現語 `absent`）: **30 文**
  - `bin 0–9`（最希少帯 `rarest`）: **30 文**（各ビン 3 文）
  - `bin 10–99`（9 デシル / 90 ビン）: **240 文**（各ビン 2〜3 文、各デシル 26〜27 文）
- 各ビン内で `minority_reading`（少数派読み）と `proper`（固有名詞）を最大 1 枠優先配分し、サブグループ別の標本数を確保しつつ頻度構造を維持。
- 採点ロジック（`speechfreq_yomi_scoring.py`）は公式 `SakanaAI/longtail-tts` の `scoring.py` と同一仕様（NFKC・ひらがな化・長音統一・`ぢ/づ` 正規化・レーベンシュタインアライメント完全一致・スピアマン順位相関係数 $\rho$）。SudachiPy 不要・Python 標準ライブラリのみで動作します。

---

## クイックスタート

### 1. 300 文サブセットの準備（初回のみ・データセット自動取得）
```powershell
python eval-tools/scripts/benchmark_speechfreq_yomi.py prepare
```
出力先: `eval-tools/output/speechfreq_yomi_cache/subset_300_seed20261227.jsonl`（＋構成サマリ JSON）。

### 2. Android 実機での WAV 合成（レジューム・サーマルガード対応）
まず少数件（`--limit 10`）で疎通確認してから 300 文を実行するのがおすすめです。

```powershell
# 例1: 現在 server-app で起動中のエンジンをそのまま評価（再起動なし）
python eval-tools/scripts/benchmark_speechfreq_yomi.py synthesize `
  --preset current --limit 10 `
  --out-dir eval-tools/output/speechfreq_yomi_runs/smoke_current

# 例2: LongTail-TTS INT4 / INT8 をプリセット指定で実機 300 文合成（38°C サーマルガード付）
python eval-tools/scripts/benchmark_speechfreq_yomi.py synthesize `
  --preset longtail_int4 --max-temp-c 38.0 `
  --out-dir eval-tools/output/speechfreq_yomi_runs/longtail_int4_300

python eval-tools/scripts/benchmark_speechfreq_yomi.py synthesize `
  --preset longtail_int8 --max-temp-c 38.0 `
  --out-dir eval-tools/output/speechfreq_yomi_runs/longtail_int8_300
```

- 途中で中断しても、同じ `--out-dir` で再実行すれば既存の正常な `wav/<id>.wav` を自動スキップして再開します。
- 発熱時に自動で途中停止して後で再開したい場合は `--stop-on-hot` を付与してください。
- 利用可能なプリセット:
  `current`, `longtail_int4`, `longtail_int8`, `qwen3_raw`, `qwen3_mecari`, `qwen3_yomi`, `irodori_v41_mf`, `irodori_cpu_v5_pdd2`, `chibi_yomi`, `chibi_mecari`, `pokka_mini`, `phonon_40m`, `google_tts_passthrough`, `google_tts_vc`, `lfm3_6t`

### 3. Kana-Whisper (`sbintuitions/kana-whisper`) によるかな文字起こし

#### A. ローカル PC で `uv run` 実行（グローバル Python 環境を汚さず実行可能）
```powershell
uv run --python 3.12 `
  --with torch --with transformers==4.57.3 --with librosa --with soundfile --with huggingface-hub `
  python eval-tools/scripts/benchmark_speechfreq_yomi.py asr `
  --out-dir eval-tools/output/speechfreq_yomi_runs/longtail_int4_300 `
  --device cpu --batch-size 4
```

#### B. GPU 環境（Google Colab 等）で高速実行する場合
`eval-tools/output/speechfreq_yomi_runs/<run>/wav/` と `subset_300_seed20261227.jsonl` を GPU 環境へ持ち込み、`--device cuda --batch-size 16` で `asr` サブコマンドを実行して `transcripts.jsonl` を持ち帰ります。

### 4. 採点 & インタラクティブ HTML レポート生成（標準ライブラリのみ・数秒）
```powershell
python eval-tools/scripts/benchmark_speechfreq_yomi.py score `
  --out-dir eval-tools/output/speechfreq_yomi_runs/longtail_int4_300
```
出力: `scores.jsonl`, `by_frequency.csv`, `by_decile.csv`, `summary.json`, `report.html`（誤読箇所ハイライト＋`<audio>` 試聴付き）。

> **G2P 単体評価（音声合成・ASR なし）**: 読み変換フロントエンド（`Google Mecari` / `chibi-yomi` 等）が出力した `{"id": "...", "kana": "..."}` JSONL に対し `--transcripts <path> --skip-wav-verify` を渡すと、全 300 文（または `--size 0` で全 15,150 文）を数秒で採点できます。

### 5. 複数エンジンの横並び比較
```powershell
python eval-tools/scripts/benchmark_speechfreq_yomi.py compare `
  --runs-dir eval-tools/output/speechfreq_yomi_runs `
  --out-dir eval-tools/output/speechfreq_yomi_runs/comparison
```
出力: `comparison.json`, `comparison_report.html`。

---

## ライセンス順守ルール（重要）

`SakanaAI/speechfreq-yomi-bench` のオリジナル素材は **SpeechFreq-Yomi Evaluation License v1.0 (`speechfreq-yomi-eval-1.0`)** に基づく**評価専用データセット**です。

- **許可**: 学術・商用を問わない評価・ベンチマーク・モデル選定・エラー分析（結果公開時は `SpeechFreq-Yomi (Sakana AI)` をクレジット表記）。
- **禁止**:
  1. 本データセットや派生音声・文字起こしを AI モデルの学習・ファインチューニング・蒸留に使うこと。
  2. **誤読したベンチマーク単語を `en_katakana_words.tsv` や `automation/dictionary_helper.py` 等の発音辞書・正規化ルールへ追加・最適化すること**（Section 3(b)）。
- データセット本体は git 管理せず `eval-tools/output/` にキャッシュ運用してください。
