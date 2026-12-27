# Local TTS Closed-Loop Automation (`automation/`)

毎日 6:00 / 18:00 JST に Antigravity 定期自動化から実行し、ローカル TTS の動向監視・トリアージ・辞書/正規化の自動改良・検証キュー蓄積を行う基盤です。

## ファイル構成

- `watch_targets.json`: 監視対象の一次ソース（GitHub Releases/Commits・Hugging Face TTS・arXiv）
- `fetch_tts_sources.py`: 一次ソースを収集し、`radar_ledger.jsonl` と照合して未確認トピック＋ADB実機接続状況を出力
- `ledger.py`: 台帳・キュー・実験ログを操作する CLI
  - `radar_ledger.jsonl`: 既読・トリアージ済みトピック台帳
  - `queue.jsonl`: Step 2+（実機ベンチ／エンジン改良／新モデルPoC）向け検証タスクキュー
  - `experiment_log.jsonl`: ベンチ・評価試行の採択/棄却ログ
- `dictionary_helper.py`: `en_katakana_words.tsv` と Kotlin/Python 正規化辞書の整合性チェック＆安全更新ヘルパー
- `tests/test_automation.py`: 自動化基盤のユニットテスト

## 主なコマンド

```powershell
# 1. 一次ソース収集＋ADB接続確認（未確認トピック優先表示）
python automation/fetch_tts_sources.py --since-hours 48 --out automation/output/latest_fetch.json

# 2. 辞書・正規化・コーパス整合性チェック
python automation/dictionary_helper.py verify

# 3. 辞書への安全追加（Track A）
python automation/dictionary_helper.py add-tsv --word "gguf" --reading "ジージーユーエフ"
python automation/dictionary_helper.py add-glossary --term "Pokka" --reading "ポッカ"

# 4. トリアージ記録 & キュー投入
python automation/ledger.py record-radar --id "hf:model:..." --title "..." --url "..." --track B --status queued --summary "..."
python automation/ledger.py enqueue --id "bench-..." --track B --priority 8 --engine "irodori-tts-onnx" --title "..." --url "..." --plan "..."

# 5. 自動化テスト実行
python -m unittest discover -s automation/tests -p "test_*.py"
```

## 安全ルール
- `main` ブランチや開発中ワーキングツリーは直接変更せず、辞書改良 PR は `git worktree` 上の隔離ブランチ（`auto/dict-YYYYMMDD-HH`）で作成する。
- 実機（ADB）が未接続またはバッテリー温度 >= 38°C の場合は実機ベンチをスキップし、`queue.jsonl` に保持して PC テストのみ実行する。
