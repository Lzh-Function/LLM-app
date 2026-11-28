# ローカル LLM & 音声制作環境

WSL2 + Dev Containerで、ローカルGPUやColabのLLMを **Codex・DeepSeek Harness（DSH）** から使う環境です。ブラウザのチャットでは画像入力、ウェブ検索、音声会話を利用できます。音声作品制作とリソース監視も同じ `./llm` コマンドから起動します。

**[使い始める](#使い始める)** · **[現在のモデル](#現在の-llm)** · **[構成](#構成)** · **[ドキュメント](#ドキュメント)**

> **このリポジトリの範囲**
>
> ソースコードと設定・手順書を管理しています。モデルの重み、推論エンジン本体、音声データは別途取得します。

## できること

| 入口 | 主な機能 | 詳細 |
| --- | --- | --- |
| **チャット** · `localhost:5070` | 3 モデルの切り替え、思考モード・コンテキスト長の調整、会話履歴の保存と再開 | [llm-chat](llm-chat/README.md) |
| **画像・ウェブ検索** · チャット内 | 画像の添付・貼り付け、必要に応じた検索とページ取得、出典付きの回答 | [画像添付](llm-chat/README.md#画像添付) / [ウェブ検索](docs/03-web-search.md) |
| **音声会話** · チャット内 | マイク録音の文字起こし、AivisSpeech / VOICEVOX / Irodori による読み上げ、声ライブラリ | [音声チャット](docs/06-voice-chat.md) / [Irodori](docs/08-irodori-tts.md) |
| **音声作品制作** · `localhost:5080` | 声の説明や参照 WAV から長文合成、複数話者の原稿、作品の保存・再制作・ZIP 出力 | [voice-synthesize](voice-synthesize/README.md) |
| **ローカルエージェント** · ターミナル | Inkling・Qwen3.5-9B・Gemma 4・Bonsai 2をCodexまたはDSHで利用。画像入力と検索MCPに対応 | [エージェント連携](codex/README.md) |
| **Colabエージェント** · A100 | Qwen Flash Next・Inkling SQ-20をCodexまたはDSHで利用。GLMはCodex対応 | [Qwen・Inkling](colab/qwen/README.md) / [GLM](colab/glm/README.md) |
| **リソース監視** · `localhost:5090` | ローカル・ColabのCPU / GPU / RAM / VRAM / ディスク / 温度と、モデル情報・トークン速度を一覧表示 | [LLM Observatory](resource-dashboard/README.md) |

## 起動コマンド

| 短いコマンド | 動作 |
| --- | --- |
| `./llm u` / `./llm u c` | Colab Qwen無検閲版をDSH / Codexで起動 |
| `./llm u dc` / `./llm u cc` | 稼働中のQwen無検閲版にDSH / Codexで接続 |
| `./llm i` / `./llm i c` | ローカルInklingをDSH / Codexで使う |
| `./llm c q` / `./llm d g` | ローカルQwen3.5-9BをCodexで使う / GemmaをDSHで使う |
| `./llm colab g c -u` | Colab GLM Flash無検閲版をCodexで起動 |
| `./llm colab i d` | Colab Inkling SQ-20をDSHで起動 |

ローカルモデルの短縮名は `q`（Qwen3.5-9B）、`g`（Gemma）、`b`（Bonsai）、`i`（Inkling）。既存の長い起動コマンドも使える。

別の作業ディレクトリからは `/workspace/LLM/llm` と呼べます。全コマンドを確認するには `./llm --help` を使います。

| 用途 | コマンド |
| --- | --- |
| チャットUI | `./llm chat` |
| 音声作品UI | `./llm studio` |
| リソース監視 | `./llm dashboard` |
| 起動設定のあるローカルモデル一覧 | `./llm model` |
| チャット用モデルAPI | `./llm model qwen3.5-9b`、`./llm model gemma4-26b-a4b`、`./llm model ternary-bonsai-2-27b-abliterated` |
| ローカルCodex用API | `./llm codex qwen-9b`、`./llm codex bonsai` |
| ローカルのエージェント | `./llm c <モデル>` / `./llm d <モデル>` · [モデルと設定](codex/README.md#ローカルモデルをcodexdeepseek-harnessで使う) |
| Colab | `./llm colab qwen codex`、[`./llm colab qwen dsh`](colab/qwen/README.md#deepseek-harnessdshで使う)、`./llm colab glm codex --variant full`、[`./llm colab inkling dsh`](colab/qwen/README.md#inkling-2-miniを標準a100で使う) |
| 音声バックエンド単体 | `./llm voice aivisspeech`、`./llm voice voicevox`、`./llm voice irodori`、`./llm voice qwen` |

Colabの状態確認と停止には `./llm colab <q|g|i> status` / `stop` を使います。Qwen無検閲版では `./llm u status` / `./llm u stop` も使えます。

## 使い始める

### 初めて導入する場合

この環境の構築・実測条件は **RTX 5070（VRAM 12GB）、物理 RAM 64GB / WSL 上限 48GB、Ubuntu 24.04** です。
Python 環境とアプリの起動には `uv` を使います。ハードウェアや依存ツールの詳細は [環境一覧](docs/README.md#環境) を参照してください。

使いたい機能に合わせて、先に必要なファイルを取得します。

| 使いたい機能 | 導入するもの | 手順 |
| --- | --- | --- |
| Qwen3.5 / Gemma 4 のチャット | llama.cpp、選んだモデルの GGUF、画像エンコーダー | [モデルのセットアップ](docs/01-setup-models.md) |
| Bonsai Abliterated のチャット | Prism ML 版 llama.cpp、PQ2_0 の GGUF、画像エンコーダー | [Prism ML fork の導入](docs/01-setup-models.md#bonsai-2-専用の-prism-ml-fork) |
| ローカルInkling | Strata Terminal 0.2.21以降、Hugging Faceの `hf` CLI | [初回起動](#ローカルエージェントを起動する) |
| Colab | Colab CLI、初回のGoogle Drive認証 | [Qwen・Inkling](colab/qwen/README.md) / [GLM](colab/glm/README.md) |
| 録音・読み上げ | faster-whisper のモデル、使う音声エンジンと音声モデル | [音声チャットの導入](docs/06-voice-chat.md) |
| Irodori / Qwen の音声制作 | 各 TTS の専用ランタイムとモデル | [Irodori](docs/08-irodori-tts.md) / [Qwen3-TTS](docs/09-qwen-tts.md) |

### チャットを開く

導入済みの環境では、次のコマンドで起動できます。以下の例は `/workspace/LLM` に配置した場合です。

```bash
cd /workspace/LLM
./llm chat
```

1. ブラウザで **[http://localhost:5070](http://localhost:5070)** を開く。
2. 画面上部でモデルを選び、**「切り替え」** を押す。
3. 状態が **`ready`** になったらメッセージを送る。

画像は「画像添付」または貼り付けで追加できます。「履歴を保存」をオンにすると会話を JSON / Markdown で保存し、後から続きを話せます。
ウェブ検索と読み上げは起動時オフ。必要なときに画面からオンにします。ウェブ検索を使う場合、検索語と閲覧 URL は外部サービスへ送信されます。

### 音声作品を制作する

初回は使う TTS をセットアップします。Irodori と Qwen はそれぞれ導入できます。

```bash
cd /workspace/LLM
bash irodori-tts/setup.sh   # Irodori を使う場合
bash qwen-tts/setup.sh      # Qwen3-TTS を使う場合
```

制作画面を起動します。

```bash
cd /workspace/LLM
./llm studio
```

**[http://localhost:5080](http://localhost:5080)** で音声エンジンを選び、声の説明と原稿を入力して作品を合成します。
参照 WAV のアップロードや、`[speaker A]` / `[speaker B]` で区切った複数話者の原稿にも対応しています。
完成 WAV・原稿・設定・作品専用の参照音声はまとめて保存され、ZIP で取得できます。
操作の詳細は [音声制作の README](voice-synthesize/README.md) を参照してください。

GPU 音声の起動時はチャットの LLM をアンロードし、制作中の LLM 再ロードをブロックします。
終了時は **「音声OFF・GPU解放」** を押し、チャット側で使うモデルを再度ロードします。制作 UI は `llm-chat` が停止していても利用できます。

### ローカルエージェントを起動する

CodexはCodex CLIを、DSHはNode.js 24.9以降で次のパッケージを用意します。

```bash
npm install --prefix .runtime/dsh/install @deepseek-ai/dsh@0.2.2-rc.5
```

```bash
./llm i c      # ローカルInklingをCodexで使う
./llm i        # ローカルInklingをDSHで使う
./llm c q      # ローカルQwen3.5-9BをCodexで使う
```

ローカルInklingの初回起動では、重みと画像エンコーダーをHugging Faceから取得します。DSHは端末に表示されたURLを開きます。ローカルの既定ポートは3082です。

エージェント用サーバーの新規起動時は **256K・1枠・出力上限65,536トークン・192Kで自動圧縮**。CodexとDSHの両方で画像入力とWeb検索・ページ取得を利用できます。DSHで画像を扱うにはWeb UIで添付するか、`read_image`でファイルを読み込みます。

同じGGUFモデルに複数クライアントをつなぐ場合は、先に別端末で `./llm agent <モデル> start` を起動します。ローカルInklingはクライアント終了後も起動しており、`strata launch --stop --preset inkling-local-256k` で停止できます。既存の `codex -p qwen-9b` / `codex -p bonsai` で使う手順も [エージェント連携のREADME](codex/README.md) にあります。

## 現在の LLM

`./llm model` はブラウザチャットで使えるGGUFモデルを表示します。以下の4モデルはエージェントから使え、いずれも画像入力に対応します。

| ローカルモデル | 量子化・種類 | 推論エンジン / 配置 | チャットの既定コンテキスト |
| --- | --- | --- | ---: |
| **Qwen3.5-9B** | UD-Q5_K_XL · Dense 9B | llama.cpp / 全層 GPU | 32K |
| **Gemma 4 26B-A4B** | UD-Q4_K_XL · MoE 26B / active 4B | llama.cpp / GPU + CPU | 32K |
| **Ternary Bonsai 2 27B Abliterated** | Hikari07jp v0.1 · PQ2_0 · Dense 27B | Prism ML fork / 全層 GPU を優先 | 16K |
| **SC117 Inkling 2 Mini Abliterated** | SQ-10 · MoE | Strata / GPU + RAM | エージェント専用 |

1K は 1024 トークンです。UI では最大 256K まで指定できますが、対応上限はこの PC での動作を保証する値ではありません。
詳細は [チャットのコンテキスト長](llm-chat/README.md#コンテキスト長) を参照してください。ColabプロファイルのGPU、量子化、設定は [Qwen・Inkling](colab/qwen/README.md) と [GLM](colab/glm/README.md) に記載しています。

> **GPU の使い分け**
>
> この VRAM 12GB 構成では LLM は 1 モデルずつ使い、チャット用と Codex 用のサーバーも切り替えて利用します。
> AivisSpeech / VOICEVOX / Irodori Small-MF の会話用読み上げは CPU、Irodori Large / Qwen3-TTS の声作成・作品合成は GPU を使います。

## 構成

```mermaid
flowchart LR
    Browser["ブラウザ"] --> Chat["llm-chat :5070"]
    Browser --> Studio["voice-synthesize :5080"]
    Chat --> Models["llama.cpp / Prism ML<br/>LLM API :5071"]
    Chat --> Search["ウェブ検索・ページ取得"]
    Chat --> Speech["CPU 音声<br/>文字起こし・読み上げ"]
    Studio --> TTS["GPU 音声<br/>Irodori Large / Qwen3-TTS"]
    Agents["Codex / DSH"] --> Local["ローカル推論<br/>llama.cpp / Prism ML / Strata"]
    Agents --> Colab["Colab A100<br/>SSHトンネル経由"]
```

チャットは各ディレクトリの `model.toml` を読み、選んだモデルを `./llm model <ID>` 経由で起動します。
モデルの切り替え時は前のプロセスを停止し、履歴を引き継ぎます。
単体のモデルAPIは `./llm model <ID>` で起動し、既定では `http://127.0.0.1:5071/v1` に OpenAI 互換 API を提供します。

```text
LLM/
├── llm                               共通の起動入口（既存スクリプトへ引き渡す）
├── llm-chat/                         統合チャット UI・検索・音声・履歴
├── resource-dashboard/               ローカル・Colabの監視UI
├── voice-synthesize/                 独立した音声制作 UI と保存先
├── agents/                           ローカルエージェント起動・共通Web検索MCP
├── codex/                            Codexの設定・Responses変換
├── colab/                            Qwen・Inkling・GLMの起動、GPU管理とリモート準備
├── models/                           ローカルモデルの設定と重み
├── .runtime/                         Colab状態・DSH本体と履歴・監視設定（Git管理外）
├── llama.cpp/                        共有推論エンジンのラッパー
├── llama-prism/                      Bonsai 専用エンジンのラッパー
├── strata/                           StrataのPythonコード・環境（Git 管理外）
├── aivisspeech/・voicevox/            CPU 読み上げエンジンの起動スクリプト
├── irodori-tts/・qwen-tts/            音声モデルの導入・バックエンド
├── download-mmproj.sh               Qwen3.5・Gemma・Bonsai の画像モデル取得
└── docs/                             構築記録・運用・実測
```

## ドキュメント

詳細の入口は **[ドキュメント一覧](docs/README.md)**。目的に合わせて以下から進めます。

| 読みたい内容 | ドキュメント |
| --- | --- |
| モデル・推論エンジンの導入、単体 API、性能実測 | [01 · セットアップ](docs/01-setup-models.md) |
| チャットの設計、API、会話履歴 | [02 · チャット UI](docs/02-chat-ui.md) |
| 検索ツール、プロバイダ追加、思考ループ対策 | [03 · ウェブ検索](docs/03-web-search.md) |
| ローカル Codex の設定・コンテキスト・GPU 運用 | [04 · Codex](docs/04-codex.md) |
| 起動停止、ログ、メモリ、トラブル対応 | [05 · 運用](docs/05-operations.md) |
| 録音・文字起こし・AivisSpeech・VOICEVOX | [06 · 音声チャット](docs/06-voice-chat.md) |
| Flash Next SC117、Strata の導入と実測 | [07 · Strata](docs/07-strata.md) |
| Irodori、声ライブラリ、CPU / GPU 合成 | [08 · Irodori-TTS](docs/08-irodori-tts.md) |
| Qwen の声作成・クローン・長文制作 | [09 · Qwen3-TTS](docs/09-qwen-tts.md) |
| 保存容量、モデルの役割、整理の実施結果 | [10 · 容量調査](docs/10-storage-audit.md) |
| BonsaiのCodex連携・96K設定と実測 | [11 · Codex Bonsai](docs/11-codex-bonsai.md) |
| Qwen3.5-9BのCodex連携・128K設定と実測 | [12 · Codex Qwen3.5-9B](docs/12-codex-qwen-9b.md) |

## 保存先と Git 管理

| データ | 保存先 | Git 管理 |
| --- | --- | --- |
| ソース、起動スクリプト、`model.toml`、ロックファイル、手順書 | 各アプリ・モデルのディレクトリ | 対象 |
| ダウンロードした重み・推論エンジン・TTS ランタイム | モデルごとの `models/` または `weights/`、エンジンの `bin/` など | 対象外 |
| DSH本体とセッション | `.runtime/dsh/install/`、`.runtime/dsh/local/`、`.runtime/dsh/colab/` | 対象外 |
| Colabランタイムのローカル状態・監視設定 | `.runtime/colab/`、`.runtime/dashboard/` | 対象外 |
| 保存した会話（JSON / Markdown） | `llm-chat/history/` | 対象外 |
| 会話用の声ライブラリ | `llm-chat/voice-library/` | 対象外 |
| 音声作品（WAV・原稿・設定・参照音声・ZIP） | `voice-synthesize/productions/` | 対象外 |
| 過去のFlash Nextの入力・応答記録 | `.runtime/archive/qwen3.8-flash-next/codex-traces/` | 対象外 |
| Qwen3.5-9B Codex の入力・応答記録 | `models/qwen3.5-9b/codex-traces/` | 対象外 |
| Bonsai Codex の入力・応答記録 | `models/ternary-bonsai-2-27b-abliterated/codex-traces/` | 対象外 |

除外ルールは [.gitignore](.gitignore) で管理しています。クローン後は必要な重みとランタイムを各環境で取得し直してください。
認証情報・会話履歴・音声作品は private リポジトリでもコミットしません。

```bash
# コミット前に追加対象を確認
git status --short

# 指定したパスの除外理由を確認
git check-ignore -v <パス>
```

新しいモデルや生成物を追加した場合は `.gitignore` も更新します。既に追跡済みのファイルには除外ルールが効かないため、
必要なら `git rm --cached <パス>` で追跡を外します。秘密情報をコミットした場合は、履歴からの除去と認証情報の更新が必要です。
