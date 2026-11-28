# 04. Codex CLIとQwen3.8 Flash Next / Strata

> Flash Nextのローカルモデルデータと起動経路は2026-10-31に削除済み。以下のFlash Next関連の設定と実測は過去の記録。現在のローカルCodex連携は[Codex README](../codex/README.md)を参照。

Codexの既定モデルは従来のGPT（この環境では`gpt-6.1-sol`）。
Qwen3.5-9Bは`./llm codex qwen-9b`と`codex -p qwen-9b`で使う。[設定・実測](12-codex-qwen-9b.md)を参照。
セットアップはBonsai用の`codex -p bonsai`も導入する。Bonsaiの96K設定と実測は[11-codex-bonsai.md](11-codex-bonsai.md)を参照。
`codex -p flash-next`を指定したときだけ、導入済みのSC117版Qwen3.8-Flash-Next GSQ-RCO abliterated IQ3_XXSを利用する。
Strataの`/v1/responses`を使い、ファイル編集・シェル実行・ツール結果を返して続けるエージェント操作に対応する。
Codex CLI 0.159.2、Strataエンジン0.1.40で確認した。モデル重みの導入手順は[07-strata.md](07-strata.md)。

## 1. 設定と起動

この環境の`/home/vscode/.codex/flash-next.config.toml`は設定済み。
通常のGPTは`codex`で起動する。Qwenの導入・再設定と利用は次のとおり。

```bash
cd /workspace/LLM
uv run codex/setup.py
# ターミナル1: Codex用のローカルサーバー
./llm codex flash-next
# ターミナル2: 作業ディレクトリでQwenを指定
cd /path/to/project
codex -p flash-next
# 非インタラクティブ
codex exec -p flash-next "指示"
```

旧Qwen3.6 / llama.cpp用の`qwen-local.config.toml`は削除した。Flash Nextのプロファイル名は`flash-next`。旧`qwen`はFlash Nextの互換名として残す。Qwen3.5-9Bは`qwen-9b`で指定する。
セットアップはQwenのモデル・プロバイダー・専用カタログ・コンテキストを別ファイルに保存する。
以前のグローバルQwen設定が残っていれば、導入前のバックアップからGPT設定を復元し、プロジェクトの信頼設定や追加したMCP等を保持する。
再実行しても既定のGPT設定を変更しない。
以前の設定は`~/.codex/config-backups/flash-next-<日時>/`へ退避する。モデル重みやチャットUIのモデル一覧は削除しない。

設定の元は`codex/flash-next.config.toml`、専用モデル情報は`codex/models.json`。基本指示はセットアップ時に`codex debug models --bundled`でインストール済みCodexの標準GPTモデルから取得し、`base_instructions`と`model_messages`をそのまま専用カタログへ登録する。独自の短縮指示は使わない。
セットアップは`CODEX_HOME`があればその場所へ、なければ`~/.codex`へ書き込む。
`flash-next-models.json`にはFlash Next一モデルだけを登録する。CodexがOpenAIモデル用の大きなフォールバック定義を使うことを避け、実際のコンテキスト・推論レベル・ツール形式を指定する。

Qwenプロファイルの内容は次の設定。Qwenはログイン・APIキーを要求しない。GPTは従来の認証を使う。

```toml
model = "qwen3.8-flash-next-sc117-abliterated-iq3_xxs"
model_provider = "strata"
model_catalog_json = "/home/vscode/.codex/flash-next-models.json"
model_context_window = 131072
model_auto_compact_token_limit = 98304
model_reasoning_effort = "high"
show_raw_agent_reasoning = true
sandbox_mode = "workspace-write"
web_search = "live"

[sandbox_workspace_write]
network_access = true

[model_providers.strata]
name = "Strata (local Flash Next)"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
stream_idle_timeout_ms = 600000
```

カスタムプロバイダー・`responses`・ネットワーク設定は[OpenAI公式設定リファレンス](https://learn.chatgpt.com/docs/config-file/config-reference)に対応する。
別ファイルのプロファイルを`-p`で重ねる方式は[OpenAI公式プロファイル設定](https://learn.chatgpt.com/docs/config-file/config-advanced#profiles)に従う。
Strata側のAPI、namespace/customツール、会話履歴の扱いは[Strata公式資料](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md#the-responses-api-and-codex-cli)を参照。

## 2. sandboxとインターネット

`workspace-write`で作業ディレクトリと一時領域への書き込みを許可し、`network_access = true`を既定とした。
ネット接続のための追加フラグは不要。実際のCodexのシェルからHugging FaceへHTTPSで接続し、取得したJSONの内容を確認済み。
承認ポリシーはCodexの通常の`on-request`を使う。ネット接続を有効にするためにsandbox全体を無効化する必要はない。

Qwenプロファイルの検索設定は`web_search = "live"`。現行StrataはOpenAIのホスト型`web_search`を除外するため、ネット検索は専用の`local_web_search` MCPから行う。
セットアップは`agents/search-mcp/uv.lock`に従って専用の`.venv`へ依存関係を導入し、QwenプロファイルにMCPを登録する。Codex起動時に自動接続する。APIキーと検索サーバーの手動起動は不要。

- `web_search(query, max_results=5)`：検索結果のタイトル・URL・概要を返す。最大10件、検索処理の待機上限は30秒。
- `fetch_page(url, max_chars=8000)`：HTTP/HTTPSページの本文を抽出して返す。最大20,000文字。

実装は`agents/search-mcp/server.py`。既存の`llm-chat/src/llm_chat/search/`を再利用する。検索語は検索サービスへ、閲覧URLは対象サイトへ送信される。
検索する場面・ページ本文の確認・出典URLの引用はMCPの初期化時の`instructions`とツール説明で伝える。Codex標準の基本指示は書き換えない。
MCPはローカルモデルのQwen・Bonsaiプロファイルに登録し、登録済みの他のMCPやプロジェクトの信頼設定は保持する。

```bash
codex -p flash-next mcp list
codex exec -p flash-next "Pythonの公式ドキュメントをネット検索し、ページ本文を確認して出典URLを示して"
```

2026-10-11の検証で、実際の検索MCPから検索結果とページ本文を取得した。さらにCodex CLIとStrataの模擬モデルを使い、MCPのツール定義・呼び出し・検索結果・ページ本文が3リクエストで往復することを確認した。
さらに制限された実行環境の外でRTX 5070に実Qwenをロードし、Codexから「Pythonの最新安定版と公開日をネット検索し、公式のリリースページ本文を確認して出典URLを示す」と依頼した。実Qwen自身が検索MCPを選択し、検索1回とページ取得3回が成功した。公式本文にある版番号・公開日と一致する回答を返した。記録は`/tmp/codex-search-real-verify/`の`report.json`、`codex.jsonl`、`answer.txt`、`traces/`に保存した。
検証終了後、起動したStrataサーバーとエンジンを停止し、8080番ポートの解放・残存プロセスなし・GPUロックの解放を確認した。GPUメモリ使用量はモデルロード時11,597MiB、停止後1,195MiBだった。
MCPの入力検証と失敗時の扱いは4件、設定の保持と標準指示の登録は3件のテストで確認した。

`curl`やPythonからのネット取得は利用できる。QwenではAppsとmulti-agentも無効にした。
GPTにはQwen専用のカタログ・コンテキスト・機能制限を適用しない。
MCPやプラグイン、プロジェクトのAGENTS.md・スキルの設定は個別に追加できる。

## 3. GPUとサーバー

`./llm codex flash-next`は既定で`127.0.0.1:8080`に起動し、内部の`serve-codex.sh`を通じて次を行う。

1. ポートが未使用か確認。
2. 起動中のllm-chatへLLMアンロードを要求。llm-chatが停止中ならそのまま進む。
3. `irodori-tts/gpu.lock`を予約し、Strataサーバーへ継承。
4. 既存の重み・packを使い、Codex専用の設定で起動。

GPU音声がONの間は起動を拒否する。Codexサーバー稼働中はllm-chatのLLMやGPU音声の起動もブロックする。
チャット用の`serve.sh`は5071、Codex用は8080。同じGPUに二つのLLMを同時にロードしない。
停止は起動ターミナルでCtrl+C。Strataがエンジンを終了してからGPU予約を解放する。
既定ポートを変える場合は`./llm codex flash-next --port <番号>`とCodexの`base_url`の両方を揃える。

ログは`.runtime/archive/qwen3.8-flash-next/server-codex.log`（サーバー）と`strata/strata-codex-sc117-iq3_xxs.log`（エンジン）。
起動時のターミナル出力も`server-codex.log`へ追記する。Codex用は`STRATA_DEBUG=1`で、API形式への変換前の生成テキストも記録する。
確認コマンド:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/status
codex --strict-config doctor --summary  # 既定のGPT設定の診断
nvidia-smi --query-gpu=memory.used --format=csv,noheader
```

### 入力・思考・応答の確認

`./llm codex flash-next`はStrataのAPI監視画面を有効にする。サーバー起動後に
`http://127.0.0.1:8080/api-monitor`を開き、リクエストを選んでInput・Reasoning・Output・Responseを確認する。
ポートを変更した場合はそのポートへアクセスする。画面は2秒ごとに更新し、直近100件をメモリに保持する。
各欄262144文字までで、サーバーを停止すると画面の履歴は消える。

全文はリポジトリ内のラッパー`qwen3.8-flash-next/trace_server.py`が別途保存する。Strataの配布コードには変更を加えない。

```bash
# 入力・思考・回答・ツール呼び出しを生成中から追う
bash /workspace/LLM/qwen3.8-flash-next/watch-codex.sh
```

```text
qwen3.8-flash-next/codex-traces/
  live.log                         入力・思考・回答・ツール呼び出しの時系列ログ
  latest/                          最新のサーバー起動分へのリンク
  <UTC日時>-<PID>/<リクエストID>/
    request.body                   受信したリクエスト本文の元バイト列
    request.json                   入力、履歴、指示、ツール定義、生成設定の全文
    reasoning.txt                  モデルが出力した思考テキスト
    output.txt                     回答テキスト
    tools.jsonl                    ツール呼び出しと引数
    events.jsonl                   生成イベントと記録時刻
    response.http                  HTTP応答のヘッダーと本文（SSEも含む）
    response.json                  非ストリーミング応答・エラー応答
    metadata.json                  状態、HTTPコード、使用トークン、時刻
```

保存ファイルには文字数制限・100件制限・自動削除を設けない。入力がAPI側で拒否された場合も受信本文を保存する。
再起動すると新しい日時のディレクトリを作り、過去のファイルを保持する。保存先を変える場合は起動と監視の両方で`CODEX_TRACE_DIR`を指定する。
ファイルは所有者のみ読み書きできる権限で作成し、Gitの追跡から除外する。ログへの書き込みが失敗してもAPI応答を継続し、標準エラーと`metadata.json`の`trace_failed`に記録する。

ツール実行はCodex側で行われるため、その結果は次のAPIリクエストに含まれた範囲を`request.json`で確認する。
Codexが短縮したツール出力や、モデルが出力しない内部計算過程は、このサーバーでは取得できない。
Qwenのプロファイルは`show_raw_agent_reasoning = true`も設定済みで、モデルが返した思考はCodexの端末でも表示される。
この設定の意味は[公式OpenAI設定リファレンス](https://learn.chatgpt.com/docs/config-file/config-reference)を参照。

## 4. コンテキストとメモリ

Codex用は128K（131072トークン）、自動要約の閾値は98K（98304トークン）。
llm-chat側もFlash Nextは128Kが既定で、UIから256Kまで変更できる。Codex用とは別に管理する。
専用モデルカタログ・Codex設定・`strata-codex-config.json`の三つを揃えた。
Codex設定の`model_context_window`だけを大きくしても、バックエンドの上限を超えるプロンプトは拒否される。
自動要約の閾値は出力用の余裕を残した値にする。

StrataはGPUの空き領域を専門家キャッシュへ回す。そのためVRAM使用量がカードの上限に近いだけでは、コンテキストを広げられないとは判断できない。
通常はKVキャッシュを増やすと専門家キャッシュが減り、生成速度やRAM使用量に影響する。
エンジン0.1.40の`--kv-grow`は、この環境のRAM節約設定`--resident-experts`と併用できないことを実機で確認した。
Codex用はKVを起動時に確保する。WSLのKV streamingも使わない。

RTX 5070 / RAM約48GBで、128K設定に84031トークンを実際に入力し、末尾の指定文字列を正しく返した。
長文テストは約68.9秒。2秒間隔で取得したメトリクスの最大値は次のとおり。

| 項目 | 実測 |
| --- | --- |
| GPU使用量 | 11968MiB / 12227MiB |
| RAM使用量 | 約40.5GiB / 47.0GiB |
| RAMの残量 | 約6.5GiB |
| GPUの専門家キャッシュ | 32Kで約4.1GiB → 128Kで約2.7GiB |

RAM残量は計測時の全体使用量との差。テスト直後のOSの利用可能メモリも約6.5GiBだった。
GPUの専門家キャッシュが減るため、速度との交換になる。RAMに全専門家を常駐できず、一部はOSのファイルキャッシュに依存する。
128K上限すべてを埋めるテストは未実施。現時点では128Kを採用し、それ以上への拡大は実測して判断する。
長い会話を保持しても、モデルが常に全履歴を正しく利用する保証にはならない。不要なツール出力は短くし、要約と併用する。

## 5. 動作確認

128K設定での速度実測（トークンは文字数とは異なる）:

| テスト | 入力処理 | 生成 |
| --- | --- | --- |
| 起動後のCodex小規模作業、約4～5K入力 | 初回941.7トークン/秒、4.3秒 | 56.5～62.1トークン/秒、各147～187トークン生成 |
| 約84Kの反復英文入力＋英文説明384トークン | 1460.3トークン/秒、57.6秒 | 49.8トークン/秒、7.7秒 |
| 長文処理後のQwenプロファイルでの同じ小規模作業 | 初回128.0トークン/秒、31.7秒 | 37.1～53.5トークン/秒、各155～193トークン生成 |

後者のAPIリクエスト全体は約65.6秒。入力のキャッシュ再利用は0。
長文側は合成した反復入力での計測であり、実際のリポジトリ全体を使った速度評価ではない。
32Kと128Kを同じ入力・出力条件で比較していないため、128Kによる低下率は未測定。
速度は言語・出力内容・MTPの採択率・キャッシュ再利用等で変わる。
長文処理後は小さい入力でも初回処理の待ち時間が大きかった。常に50～60トークン/秒で動くとの評価ではない。

実モデルにCodexから次を指示し、生成物とコマンド実行結果を確認した。

- `fizzbuzz.py`を作成し、Pythonで1～15を実行。
- HTTPSでHugging FaceのJSONを取得。
- PythonでJSONの`id`を照合。
- ツール結果をモデルに返し、最終報告を受け取る。

128K設定で初回プロンプトは約4Kトークン。3リクエスト合計の入力13431、キャッシュ再利用8955、出力493トークン。
Codexの診断はエラー0。StrataのResponses APIテスト21件も通過した。
検証ファイルはこの環境の`/tmp/codex-flash-next-128k-smoke/`、長文テストは`/tmp/strata-codex-context-128k/`に保存した。
GPTへの復帰後も`codex -p flash-next`から同じ操作が通った。プロファイルの検証ファイルは`/tmp/codex-qwen-profile-smoke/`。
設定の移行・GPT設定の保持・再実行について`python3 -m unittest discover -s codex -p test_setup.py -v`の3テストが通過した。

この確認は小規模な実行テスト。大きなリポジトリで長時間継続するエージェント作業の品質評価ではない。

### Flash Next起動名の確認（2026-10-11）

`./llm codex flash-next`と`codex -p flash-next`で実モデルを起動し、検索MCPと公式ページ本文取得を確認した。
旧`qwen`は同じFlash Nextモデルの互換プロファイルとして維持する。Qwen3.5-9Bは別の`qwen-9b`プロファイルと8083/8084を使う。
結果は`/tmp/codex-flash-next-renamed/`。検証後はサーバー・エンジンを停止し、8080の閉鎖とGPUロック解放を確認した。
