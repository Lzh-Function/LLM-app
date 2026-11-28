# ローカルLLMのエージェント連携

## ローカルモデルをCodex・DeepSeek Harnessで使う

`./llm agent <モデル> codex` と `./llm agent <モデル> dsh` で、稼働中のローカルAPIに接続する。対象が未起動ならモデルを起動する。GGUFモデルをクライアントと同時に起動した場合は、クライアント終了時にモデルも停止する。InklingはStrataのプリセットとして起動し、後から別のクライアントも接続できる。

| モデル引数 | モデル | APIポート |
| --- | --- | --- |
| `qwen-9b` | Qwen3.5-9B | Responses 8083 / Chat Completions 8084 |
| `gemma` | Gemma 4 26B-A4B | Responses 8088 / Chat Completions 8089 |
| `bonsai` | Ternary Bonsai 2 27B Abliterated | Responses 8081 / Chat Completions 8082 |
| `inkling` | SC117 Inkling 2 Mini Abliterated SQ-10 | Strata 8080 |

```bash
./llm i c
./llm d q
./llm agent gemma codex -- exec --image ./screenshot.png -- '画像の内容を説明して'
./llm agent bonsai dsh -- headless 'READMEの構成を説明して'
```

DSHのWeb UIはターミナルに表示されるURLを使う。既定は3082で、既存のColab DSHの3080・3081と分かれている。DSHではWeb UIへの画像添付と、`read_image`によるファイル参照を使える。両クライアントにローカルのWeb検索・ページ取得MCPを接続する。

新規起動時は256Kのコンテキスト・1枠、1応答の出力上限は65,536トークン、履歴の自動圧縮は196,608トークン（192K）。出力には推論トークンも含む。起動済みのAPIに接続するときは実際のコンテキスト長を読み、既定の出力と圧縮しきい値を調整する。圧縮の既定はコンテキストの75%。個別に調整する場合はクライアント引数の区切り `--` より前に `--context 131072`、`--max-output 32768`、`--compact-at 98304` などを指定する。
GGUFモデルは128Kを超える場合にQ4 KVキャッシュを使い、コンテキスト長を固定したままGPUメモリに合わせて重みを配置する。

GGUFモデルを複数のクライアントから使う場合は、先に `./llm agent <モデル> start` を別ターミナルで実行する。ローカルGPUで別のモデルに切り替えるときは、先に起動元を終了する。Inklingは `strata launch --stop --preset inkling-local-256k` で停止できる。

InklingにはStrata Terminal 0.2.21以降と、モデル未取得の場合はHugging Faceの `hf` CLIが必要。DSHが未導入の場合は `npm install --prefix .runtime/dsh/install @deepseek-ai/dsh@0.2.2-rc.5` を実行する。

## Colab

Colab A100 high-mem + GDriveのIQ3_Sは、`/workspace/LLM/llm colab qwen codex`で起動から終了時のruntime停止まで行う。
初回は自分のターミナルでGDriveのブラウザ認証を行う。個別の起動・停止は `./llm colab qwen start` / `./llm colab qwen stop`。
無検閲版のIQ3_Sは `./llm colab qwen codex --variant uncensored` で起動する（既定は通常版）。
[Colab版の手順と確認状況](../colab/qwen/README.md)を参照。

`codex/models.json` はColab QwenとColab GLMが起動時に読み込む共通のカタログ雛形。ローカルFlash Nextの起動プロファイルを削除した後も必要。

GLM-5.3／Flashは `/workspace/LLM/llm colab glm codex` で同じ手順で起動する。既定は `flash`（Project Maya）、無検閲Flashは `--variant flash-uncensored`、通常版GLM-5.3は `--variant full`。
重みだけでなくビルド済みのA100エンジンもGDriveにキャッシュし、2回目以降は再ビルドしない。
サーバーを起動せずに3変種分のダウンロードとエンジンビルドだけまとめて済ませるなら `./llm colab glm prepare`。
[Colab GLM版の手順と確認状況](../colab/glm/README.md)を参照。

## 既存のCodexプロファイル

```bash
cd /workspace/LLM
uv run codex/setup.py
./llm codex qwen-9b
# 別のターミナルから、作業ディレクトリで:
codex -p qwen-9b
```

モデルごとにサーバーとCodexの起動名を揃える。

| モデル | サーバー起動 | Codex起動 | API |
| --- | --- | --- | --- |
| Qwen3.5-9B | `./llm codex qwen-9b` | `codex -p qwen-9b` | `127.0.0.1:8083/v1` |
| Bonsai 2 | `./llm codex bonsai` | `codex -p bonsai` | `127.0.0.1:8081/v1` |

GPUを使うモデルは一度に一つ。切り替える前にサーバーをCtrl+Cで停止する。

セットアップはFlash Nextの旧プロファイルをバックアップして削除し、Qwen3.5-9BとBonsaiの設定を導入する。通常の`codex`は従来のGPTを使う。
基本指示はセットアップ時にインストール済みCodexの標準GPT指示を取得する。ネット検索には専用の`local_web_search` MCPを使う。

## Bonsai 2 27B Abliterated

同じセットアップで`bonsai`プロファイルも導入する。

```bash
cd /workspace/LLM
uv run codex/setup.py
./llm codex bonsai
# 別のターミナルで、作業ディレクトリから:
codex -p bonsai
```

既存のPQ2_0重みをPrism版llama.cppでロードし、Responses変換を介してCodexへ接続する。
標準GPT指示、ファイル編集・シェル実行、検索MCP、思考の表示と全文記録を使用する。コンテキストは98,304トークン、自動要約は73,728トークン。推論レベルの既定は`medium`。
重みとq8_0のKVキャッシュをGPUに置く。起動前にllm-chatをアンロードし、共有GPUロックを予約する。QwenとBonsaiは一台のGPUで切り替えて使う。Ctrl+Cでサーバーとエンジンを停止する。

APIは`127.0.0.1:8081/v1`、バックエンドは`127.0.0.1:8082`。記録は`models/ternary-bonsai-2-27b-abliterated/codex-traces/`にQwenと同じファイル形式で保存する。

```bash
bash /workspace/LLM/models/ternary-bonsai-2-27b-abliterated/watch-codex.sh
```

`latest/`は最新の起動分、`live.log`は生成中から追える時系列ログ。`CODEX_TRACE_DIR`で保存先を変更できる。サーバーログは`server-codex.log`、エンジンログは`codex-engine.log`。
全文確認には保存ファイルと上記コマンドを使う。
設定・メモリ配置・速度の実測は[11-codex-bonsai.md](../docs/11-codex-bonsai.md)を参照。

## Qwen3.5-9B

```bash
./llm codex qwen-9b
# 別のターミナルで、作業ディレクトリから:
codex -p qwen-9b
# 全文の生成ログを追う:
bash /workspace/LLM/models/qwen3.5-9b/watch-codex.sh
```

既存の`Qwen3.5-9B-UD-Q5_K_XL.gguf`と画像エンコーダーを標準llama.cppでロードする。
Bonsaiと共通のResponses変換を使い、標準GPT指示・編集・シェル・検索MCP・思考表示・全文記録に対応する。
コンテキストは131,072トークン、自動要約は98,304トークン。GPU上のq8_0 KVキャッシュを使う。
`medium`はthinking有効、`none`は無効。細かな推論強度は公開しない。
記録は`models/qwen3.5-9b/codex-traces/`、バックエンドは`127.0.0.1:8084`。
チャット側のコンテキスト設定とは独立している。
実測と選定結果は[12-codex-qwen-9b.md](../docs/12-codex-qwen-9b.md)を参照。
