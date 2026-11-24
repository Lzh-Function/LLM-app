# Colab A100でGLM-5.3をCodexから使う

GLM-5.3／GLM-5.3-Flashを、ColabのA100 high-memで実行する。
起動時に**3変種**から選び、それぞれエンジンが異なる（`flash`はProject Maya、他2つはllama.cpp）。
GGUFのshardであるモデル本体は、Hugging FaceからColabの一時SSD `/content/glm53-a100/model-data/` へ直接ダウンロードし、GDriveには置かない。
Mayaのpackとビルド済みエンジンはGDriveの `MyDrive/GLM53-data/` に保存する（Qwenの `MyDrive/Strata-data/` とは別フォルダ）。
エンジンがモデルを読み出すのは常にSSD側で、Drive上のGGUFへ退避する経路は無い。ローカルPCへモデルはコピーしない。ソース、Python環境、ビルドの作業ファイルもColabの一時ディスクに置く。
SSHでAPIをローカルの `127.0.0.1:8086` へ転送する。サーバー側は専用の `127.0.0.1:18081` のみで待ち受ける。
ColabのJupyterが使う8080番との競合を避け、ビルド・取得より前にポートの空きを確認する。
選定根拠と容量・速度の予算は [docs/14-colab-glm53-runtime-plan.md](../../docs/14-colab-glm53-runtime-plan.md)。
起動・停止・診断はリポジトリ直下の `./llm colab glm ...` を使う。

## 変種の選択

既定は `flash`。

```bash
./llm colab glm codex                              # flash（既定・Maya）
./llm colab glm codex --variant flash-uncensored   # 無検閲Flash（llama.cpp）
./llm colab glm start --variant full --context 32768
```

| variant | 配布 | 量子化 | 重み | エンジン | context |
| --- | --- | --- | ---: | --- | ---: |
| `flash` | [peasantsmith/GLM-5.3-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) `Maya-L` | gate/up IQ3_S・down IQ4_XS・一部Q5_K | 156.32GB / 145.58GiB（4分割） | Project Maya 1.1.1 | 32768 / 65536 / **131072** / 262144 |
| `flash-uncensored` | [BoldingBuilds/orcarouter_GLM-5.3-Flash-Uncensored-GGUF](https://huggingface.co/BoldingBuilds/orcarouter_GLM-5.3-Flash-Uncensored-GGUF) `IQ3_XXS` | IQ3_XXS | 134.31GB / 125.08GiB（3分割） | llama.cpp | 32768 / 65536 / **131072** / 262144 |
| `full` | [autotrust/GLM-5.3-GGUF-DGX-Spark](https://huggingface.co/autotrust/GLM-5.3-GGUF-DGX-Spark) `SLIM-E192` | routed experts IQ2_XXS、256→192 expert | 160.76GB / 149.72GiB（4分割） | llama.cpp | 32768 / **65536** |

`flash`と`flash-uncensored`はCodexの`view_image`で画像を読める。`full`は画像用ファイルが配布されていないためテキスト専用。`--context` の選択肢は変種ごとに `manifest.json` が持つ。既定は上の太字。
Flash系の262144は明示指定のみ。Mayaの固定版は対話式メニューが131072までだが、`--context 262144` の明示指定は受け付ける。現在のA100上で動くMayaは学習上限1048576と、131072時のKV cache 1.13GBを報告したため、262144時は約2.26GBと見込む。262144での実ロード・長文推論速度は未測定。Codexの自動圧縮開始は設定上196608トークン（contextの75%）。既存runtimeのcontextは`client --context`では変更されず、次回の`start`/`codex`で指定する。

```bash
./llm colab glm codex --variant flash --context 262144
./llm colab glm start --variant flash-uncensored --context 262144
```
Codexのモデル名は `glm-5.3-flash-maya-l` / `glm-5.3-flash-uncensored-iq3_xxs` / `glm-5.3-slim-e192`。
**同時起動はできない。** 重みの合計がRAM+VRAM（246.44GiB）を超えるため、1runtimeで1変種だけ。
切り替えは `stop` → 別の `--variant` で `start`。重みはruntimeの一時SSDへ置くため、新しいruntimeでは再取得する。
`client` は起動中の変種をAPI応答から判定して接続するため、`client --variant` は起動中の変種と違うと失敗する。

## 初回に必要な操作

GDriveに残るのはエンジンビルド成果物とMayaのpackだけなので、**クラウド側の空きは数GB**で足りる。3変種分のGGUF（合計451.39GB）はGDriveを経由せず、Hugging FaceからColabの一時SSD（約253GB）へ直接入る。
SSDには本体のほかにMayaのpackとDriveFSの読取キャッシュも載るため、取得前に `Runtime SSD free` で空きと必要量を表示し、足りなければダウンロードを開始しない。
Drive側の空きはDrive APIの `storageQuota` で確認する。ColabのDriveFSマウントが返す空き容量は一時ディスク／キャッシュの値なので、GDrive全体の空きとして扱わない。
Driveマウント時のブラウザ認証では**表示された要求権限をすべて選択して許可**する。許可後はターミナルに戻ってEnterを押す。Hugging Faceのトークンは任意（[Hugging Faceトークン](#hugging-faceトークン任意)参照）。無くても無認証でダウンロードできる。

```bash
cd /workspace/LLM
./llm colab glm codex
```

この1コマンドが runtime作成→GDriveマウント・認証→ソース取得・**エンジンビルド（sm_80）**→GGUF取得（SSDへ直接・SHA-256は転送中に検証）→（Mayaは）pack生成→サーバー起動→Codex起動を行う。
`flash` の初回は Maya のエンジンと画像エンコーダーのコンパイル、pack 生成（全テンソルのインデックスと小さなfloat重み・tokenizerで1〜2GB。expertはGGUFに残る）が加わり、`flash-uncensored`／`full` は llama-server のビルドになる。
初回準備の待機上限は既定240分、runtime全体の上限は6時間。必要なら `--startup-minutes 300 --max-hours 8` で変える。
**Codexを終了するとSSH接続とモデルを終了し、GDriveの同期完了を待ってから `colab stop -s glm53-a100` を実行する。**
同期待ちはColabの `flush_and_unmount()` と同じ最大24時間（`--flush-minutes` で変更可）。同期が終われば直ちに停止する。上限やエラーで同期を確認できなければruntimeを残す。同期待ち中はA100の利用時間を消費する。

## 2回目以降はDriveのキャッシュを使う

初回に作ったエンジンとMayaのpackは、変種・エンジンごとにDriveへ保存し、次回以降は再ビルドしない。モデル本体はruntimeごとにHugging Faceから取り直す。

```
MyDrive/GLM53-data/
├── models/Maya-L/pack/       Mayaが生成したpack（index.txt・dense.bin・tokenizer）
└── engines/
    ├── llama-<sig>/llama-server
    ├── maya-<sig>/{strata, MAYA-BUILD.json, vision/{strata-vision, MAYA-BUILD.json}}
    └── maya-packs.json       「Mayaのビルド + context」からpackの保存先を引く索引
```

- 本体はSSD上にある間だけ `.verified.json` を持つ。同じruntimeでサーバーを再起動すればサイズ・SHA-256がmanifestと一致するため転送も全量ハッシュも省き、ログは `Verified runtime SSD copy (no transfer)`。
- Driveに残すpackとエンジン成果物では、サイズ・`.verified.json` が一致すれば再取得も全量ハッシュも省く。更新日時の比較は既定で省略する。再検証は `--reverify`。
- 検証記録の不一致や `--reverify` で再検証するときは、ダウンロードはし直さず、検証後に記録を更新する。検証開始・20秒ごとの読取GBと速度・完了を表示する。

`--skip-cache-mtime` はDrive側のキャッシュで既定で有効。Drive同期後の更新日時の差を無視して検証済みキャッシュを使うため、指定は不要。
ログは `Verified cache (mtime check skipped)`。
モデル本体は常に転送中にSHA-256を検証するため、更新日時の判定は使わない。既存のSSDコピーで全量再検証が必要なのは `--reverify` を付けたときだけで、ログは `Runtime SSD copy needs a SHA-256 recheck`。従来の更新日時比較を使う場合は `--no-skip-cache-mtime` を付ける。

```bash
./llm colab glm codex
./llm colab glm start
./llm colab glm prepare
./llm colab glm start --reverify # 全量SHA検証
```

- `--repack` は無い。Mayaは `models/Maya-L/pack/native_experts.txt` が同じGGUFを指し、`index.txt`・`dense.bin`・tokenizerが揃っていればpackを作り直さない。
- `<sig>` は「エンジン種別 + 固定commit + nvccのパスとバージョン + libc + CPU flags」のSHA-256先頭20桁。これらの条件が変わると再ビルドになる。
- 復元した Maya の `build/strata` と `MAYA-BUILD.json`、画像エンコーダーの`build-vision/bin/strata-vision`とstampは、Maya自身の検査を通るため、一致すればコンパイルを飛ばす。
- ソース（llama.cpp、project-maya、Mayaが使うllama.cpp）と `.venv` はColabの一時ディスクに置く。runtimeごとに作り直す。

## モデル本体のHugging Face直接ダウンロード

`start` / `codex` は選択した変種のGGUFをHugging Faceから `/content/glm53-a100/model-data/` へ直接ダウンロードする。Drive上のGGUFは存在せず、DriveからSSDへコピーする経路も無い。SHA-256は転送中に計算するため、検証だけの再読込は発生しない。
Mayaの場合は同じモデルフォルダにpackを作り、完成品をDriveへ保存する。既にpackがあるときはDriveからSSDへコピーしてMayaの再ビルドを省く（`Seeding the cached Maya pack onto the runtime SSD`）。packのコピーに失敗しても起動は止めず、MayaがSSD上で作り直す。

ダウンロード開始前に `Runtime SSD free` で空きと必要量を表示し、足りなければ取得へ進まない。SSDには本体・pack・DriveFSの読取キャッシュが載るため、Mayaではpack分も確保した上で判定する。
一時ファイルは `.part` で、同じruntime内なら `Range` による続きから再開できる。SHA-256が不一致なら `.part` を捨てて先頭からやり直す。runtimeが変わるとSSDごと消えるので、本体は再びHugging Faceからダウンロードする。
ダウンロードは開始・20秒ごとの転送GBと速度・完了を表示し、ログは `Runtime SSD model body ready`。

### 実測した転送速度（2026-10-13、A100 high-mem）

| 経路 | 実測 |
|---|---|
| Hugging Face 単一ストリーム | 154.7 MB/s |
| Hugging Face 4並列 Range | 294.2 MB/s |
| DriveFS 読み（キャッシュ済み） | 73.0 MB/s |
| 一時SSD 書き込み / 読み込み | 279 MB/s / 5.4 GB/s |

単一ストリームのままでもDrive経由のコピーより2.1倍速い（`flash` の156.32GBで約36分→約17分）。4並列は294 MB/sまで出るがそれはSSDの書き込み上限で、しかもSHA-256を転送中に刻めなくなるため再読込が加わって相殺される。1本でSHA-256を転送中に計算する現設計が実質的な最速なので、並列化は入れていない。

`full` の160.76GBはDriveコピーでは約253GBのSSDに収まらなかったが、直接ダウンロードでは本体だけで収まり、DriveFSキャッシュとの競合が消える。

## 準備だけまとめて行う

```bash
./llm colab glm prepare                  # 3変種すべて: 重み取得 + 2エンジンビルド + Mayaのpack
./llm colab glm prepare --variant full   # 1変種だけ。この場合のみ --context を指定できる
```

サーバーもCodexも起動しない。runtime作成→GDriveマウント→変種ごとのDrive・SSD空き容量確認→GGUF取得（SSDへ直接・SHA-256検証）→エンジンビルド→（`flash` は）pack生成までを1runtimeで済ませ、完了後にGDriveを同期して停止する。
変種が終わるたびにエンジンとpackをDriveへ保存してからSSD上の本体を削除する（`Released the runtime SSD copy`）ので、3変種合計451.39GBを1枚のSSDに載せず順次処理できる。本体は次回以降のruntimeで再びダウンロードする。
contextは各変種の既定値（`flash`／`flash-uncensored` は131072、`full` は65536）を使い、`--context` は `--variant` を1つに絞った時だけ受け付ける。
待機上限は既定480分、runtime全体は10時間、GDrive同期待ちは最大24時間（`--startup-minutes`・`--max-hours`・`--flush-minutes` で変更可）。
完了は `bootstrap.log` の `GLM_PREPARE_COMPLETE ["flash", "flash-uncensored", "full"]` で分かる。以後の `start`／`codex` はエンジンとpackのキャッシュを使い、初回の待ち時間がビルド待ちからダウンロード時間に変わる。
準備プロセスはこの完了行を出して正常終了する。完了行がある正常終了を `GLM_BOOTSTRAP_FAILED` と表示しない。クラウドへの保存確認は、その後の「GDriveの同期完了を確認しました。」まで待つ。

ログが更新されず、進んでいるか分からない場合は、別ターミナルで確認する。

```bash
./llm colab glm progress
```

既存のSSH接続で準備プロセスと子プロセス、GGUFの読取／書込位置、直近のログを表示する。runtimeの作成や停止は行わない。
`state=D` はI/O待ち、`R` は実行中、`S` は待機。読み取り位置の増加はSHA-256検証でも起こるので、ダウンロードと区別してログを見る。
準備待ちのログが変わらないときも、30秒ごとにこの確認コマンドを案内する。
`prepare`／`start` のログは前回の読取位置から追加された行だけを表示する。以前の末尾8行を繰り返す表示は並列実行を意味しない。
既に実行中のPythonプロセスにはローカルファイルの編集だけでは修正が反映されない。

## Hugging Faceトークン（任意）

3リポジトリはすべて `gated: false` / `private: false` なので、トークンがなくても動く。あるのは429（レート制限）の低減と、将来ライセンス同意を要求するリポジトリが増えたときの保険で、速度は上がらない。

```bash
mkdir -p ~/.config/hf
printf '%s\n' 'hf_...' > ~/.config/hf/token
chmod 600 ~/.config/hf/token
```

read-only（fine-grainedなら "Read" 権限のみ、リポジトリスコープ不要）で十分。書き込みは使わない。

`start` がそのファイルを `colab upload` で `/content/glm53-a100/.hf_token` に送る。`colab exec --env` は使わない。実体が `os.environ['KEY'] = '値'` をセルの先頭に足すだけで、値が `~/.config/colab-cli/colab.log` と `~/.config/colab-cli/history/*.jsonl` に平文で残る（sentinelで実測: log 2件 / history 1件）。upload は contents APIなのでファイル本体はこれらのログに出ない（実測: 0件）。

トークンはランタイムの一時SSDにだけ置き、GDriveには置かない。Driveは同じGoogleアカウントの他のデバイスから読めるうえ、runtimeを越えて残る。`stop` 時に削除し、runtime停止でも一緒に消える。値はログにもコマンドラインにも出さない。Hugging Faceが401/403を返した場合は無認証で自動リトライし、429は `Retry-After` を見て待つ。

## 起動・終了を分ける

```bash
# ターミナル1: 準備完了後も、このコマンドを起動したまま使う。
./llm colab glm start --variant full

# ターミナル2: 上で起動したサーバーへCodexを接続する。
./llm colab glm client
# または現在のCodex/スクリプトからAPIを呼び出す。
curl http://127.0.0.1:8086/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-slim-e192","input":"日本語で一文だけ挨拶して","max_output_tokens":64,"reasoning":{"effort":"none"}}'

# セッション終了。サーバー、トンネル、Colab runtimeを終了する。
./llm colab glm stop
# 緊急時は直接:
colab stop -s glm53-a100
```

`flash` の固定版Mayaは `/v1/chat/completions` を提供し、`/v1/responses` は提供しない。`codex` と `client` はローカルのResponses変換器を自動起動してMayaへ接続する。変換器にはJinja2が必要。システムPythonにない場合は `strata/terminal/.venv` または旧 `strata/.venv` を使う。他の2変種はサーバー本体の `/v1/responses` に直接接続する。上記の直接 `curl` は `full` / `flash-uncensored` だけで使える。
`start`のターミナルでCtrl+Cを押しても、GDrive同期待ちを経てruntimeをstopする。
`client`の終了だけでは共有runtimeを止めないため、最後に `stop` する。`codex`モードではCodex終了時に自動でstopする。
起動失敗、SSH切断、SIGTERM/SIGHUP、時間上限でも、マウント済みなら同期を確認してから停止する。同期に失敗した場合は未同期データを保護するためruntimeを残し、`stop` で再試行できる。
既存の `glm53-a100` があると新規起動は拒否する。

```bash
./llm colab glm doctor                    # ローカル依存とCodexカタログの確認。runtimeを作成しない。
./llm colab glm doctor --variant full     # 変種ごとの取得サイズとカタログを確認。
./llm colab glm status                    # runtimeとAPIの状態。
./llm colab glm progress                  # 準備中の読取位置・子プロセスを確認。新規runtimeなし。
./llm colab glm check-drive               # GDriveだけを確認し、成功・失敗どちらでもruntimeをstop。
./llm colab glm start --max-hours 2       # 初回準備を含む2時間の上限。
./llm colab glm codex --context 32768 --max-hours 3
```


同期待ちの失敗でruntimeが残った場合は `./llm colab glm stop` で再試行する。
DriveFSが完了前にマウントを外して終了した場合も、既存の認証・キャッシュで再マウントして同期を再試行する。マウントが外れただけでは同期済みと判定しない。
同期確認を省いて解放する必要がある場合だけ `./llm colab glm stop --force` を使う（未同期データを失う可能性がある）。

Drive認証後のruntime再接続・作業ディレクトリ準備は、1回最大120秒、ローカルCLIのタイムアウト時に最大3回まで接続を作り直して再試行する。
ここでColab CLI自身の接続初期化が詰まる場合もある。再試行は再実行しても結果が変わらない準備セルに限定し、モデル起動やDrive同期のセルは自動で再実行しない。
セル実行の失敗段階・待機上限・試行回数・エラー種別はローカルの `.runtime/setup-error.json` に保存する。認証情報や推論出力はこのJSONに含めない。

## 設定と保存先

- runtime起動は `colab new -s glm53-a100 --gpu A100 --high-mem`。A100（sm_80）とRAM 150GiB以上を検査し、違えばビルド・取得前に失敗する。
- Project Maya v1.1.1 commit `eb9b7ec88d6f7802f15b218b551550f749c7a94a`、llama.cpp commit `efe3626b119ff81033e309c3ba07a770bef2c546`、Mayaが使うllama.cpp commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` を固定。
- llama-serverのCMake設定は `LLAMA_BUILD_COMMON=ON`・`LLAMA_BUILD_TOOLS=ON`・`LLAMA_BUILD_SERVER=ON`。固定したllama.cppでは `tools/server` がこの条件の下にあるため、TOOLSをOFFにすると `llama-server` の対象が生成されない。テスト・examples・unified app・Web UIはOFFで、ビルド対象は `llama-server` に絞る。
- GGUFはrevision・サイズ・SHA-256で固定。分割GGUFは最初のshardを `-m` に渡し、兄弟shardは同じフォルダから読む。
- `flash` は `STRATA_GLM_RAM_RESIDENT=1 STRATA_GLM_KV_INT8=1 STRATA_GLM_RAM_HEADROOM_GB=16`、draftingはモデル自身のMTP block。画像用mmproj・vocabをSSDに取得し、MayaがCUDA版`strata-vision`をビルドする。`flash-uncensored`はllama-serverへ`--mmproj`を渡す。
- llama.cppの変種は `-ngl 99 -cmoe --moe-cache-mib <32768|16384> -fa on -np 1 --jinja --temp 0.7 --min-p 0.05`。重みがVRAM 79.39GiBを超えるため、expertはRAMに置いてGPUキャッシュで補う。
- `full`（SLIM-E192）はMTPテンソルを持たないため、speculative decodeは使わない。
- 変種ごとの `model` 名・エンジン・context選択肢・ファイル一覧は `manifest.json` の `variants` に置き、`default_variant` が既定になる。
- [公式Codex provider設定](https://learn.chatgpt.com/docs/config-file/config-reference)に従いResponses APIを使用。専用モデルカタログとCLIオーバーライドを使い、通常のCodex設定は書き換えない。
- ローカル: `codex/colab-glm/.runtime/` にSSH鍵、接続ログ、専用カタログ、`drive-sync-status.json`。git対象外、権限700。
- Colab内: `/content/glm53-a100/bootstrap.log` にビルド・取得・保護ランチャーの起動結果だけを保存する。推論中の標準出力・標準エラーはRAMに保存する。準備・起動失敗時はRAMのエンジン診断もローカルの `.runtime/bootstrap-error.log` に回収する。

永続保存先を変える場合は `--data-dir /content/drive/MyDrive/任意のフォルダ`。MyDriveの外や未マウントのディレクトリは拒否する。モデル本体のダウンロード先は常にruntime SSDの `/content/glm53-a100/model-data/` で、`--data-dir` の影響は受けない。

## 会話内容をColabのディスクへ保存しないための制限

全3変種の `start` / `codex` は共通の `../colab_privacy.py` をruntimeへアップロードし、モデル準備前に保護機能を確認する。
GPU runtimeでは保護下でCUDAの初期化も事前検査し、重み取得前にGPUとの互換性を確認する。
モデル取得・pack生成・エンジンビルドは従来どおりディスクへ保存する。`prepare` は会話サーバーを起動しないため、書き込み制限の対象外。
推論は **Landlock ABI 3以上の書き込み制限**の中で実行し、子プロセスにも制限を継承する。
Landlockが使えないkernelでは、Colab内に必要に応じて `bubblewrap` を導入し、推論専用の読み取り専用マウント名前空間へ切り替える。
この方式もモデル準備前に実際の書き込み拒否を検査する。必要なNVIDIAノードだけを持つ `/dev` を使い、SSH/APIのためネットワークは共有する。
Colabは新しい `/proc` のマウントも拒否するため、元の `/proc` を使う。CUDAが更新する自分の `/proc/<PID>/task/<TID>/comm`（RAM上のスレッド名）だけを追加で許可する。ディスクへ通じるmagic linkなどはネイティブの書き込み制限で拒否する。CUDAとpsutilのPID参照を保つため、PID名前空間と起動元のプロセスグループは維持する。
`/content`、GDrive、通常の `/tmp`、ホームなどへのファイル作成・追記・切り詰め・移動・削除を拒否する。
書き込み先はtmpfsと確認した `/dev/shm`、`/dev/null` / `/dev/zero` / NVIDIAのデバイスと、上記のprocメタデータに限定する。
bubblewrapでは `/tmp` と `/dev` もRAM上に作り、通常のディスクとGDriveのマウントが読み取り専用であることを内側のランチャーで確認する。
SSD/GDriveからのモデル重みの読み出し・読み取り専用mmapと、RAM/VRAM間のexpertキャッシュは維持する。
モデル重みのruntime SSDコピーも会話受付前の準備段階で作成する。推論中にモデルフォルダへの書き込みを広く許可する例外は設けない。

Mayaは `--no-start` で準備を済ませた設定から `serve/server.py` を直接起動する。起動時の再ビルド・設定touch・更新再起動を介さない。
MayaのエンジンログはRAMの `/dev/shm/colab-privacy-*/inference.log`、APIモニターとslot保存は無効。llama.cppも `--log-disable` を付ける。
全変種で標準出力・標準エラーをRAMへ保存し、継承したディスクのログFDを閉じ、デバッグ・トレース・dump設定を取り除く。起動失敗時はSSHでRAMの診断をローカルの `.runtime/bootstrap-error.log` に回収する。
Pythonのbytecode保存とCUDAのディスクキャッシュを止め、一時ファイルとXDGキャッシュは `/dev/shm/colab-privacy-*` に置く。
このRAM上の一時領域には会話内容が入り得る。OSのswapは無効化して確認し、RAMがディスクへ退避されないようにする（モデル重みのSSDオフロードとは別）。
core dumpのhard limitを0にする。Colabのパイプ式core handlerは管理側の読み取り専用設定なので変更しない。
代わりに、事前に `cc` でビルドした固定コードの `privacy-core-*.so` をPythonと子エンジンに継承し、各execの直後に `PR_SET_DUMPABLE=0` を設定する。
ライブラリは会話を含まないコード成果物としてColabのbootstrapフォルダへ保存する。実際のexecで適用を事前検査し、動的ELF64ではないエンジンや適用できないruntimeでは起動を拒否する。
推論中は `open` / `openat` / `fopen` / `truncate` と64bit版でも、RAM・許可したデバイス以外への書き込みを拒否する。元の `/proc` のmagic link経由のディスク書き込みも通常のファイルAPIでは拒否する。
この追加ライブラリは信頼する推論エンジンのログ・ダンプ抑制用であり、任意の未信頼コードが直接syscallを呼ぶ場合までの完全な隔離を保証するものではない。
Linux capabilitiesを落とし、対応kernelではLandlockの拒否ログも抑制する。

保護を適用できないruntimeでは、制限を弱めて起動せず失敗して終了処理へ進む。
`bootstrap.log` に `COLAB_PRIVACY_ENFORCED` が出てからAPIが利用可能になる。推論の診断ログはRAMにあり、起動失敗時にローカルへ回収できる。
変更は次回の `start` / `codex` から適用する。既存サーバーへ `client` で接続するだけでは適用されず、過去のログも自動削除しない。
Googleの管理基盤や独立した別プロセスまで含めた保存ゼロの保証ではない。

ローカルの検証は `python3 codex/test_colab_privacy.py`。実kernelでの書き込み拒否、子プロセスへの継承、ログFDの閉鎖とモデルの読み取り専用mmapを検証する。
モデル全体の保護付きAPI推論は未検証。2026-10-13のQwen A100では、保護下のCUDA初期化、PCIe計測、322MiBのembeddingのRAM固定とnative packの読込まで確認した（3分の起動試験ではAPI準備完了に到達せず終了）。GLMモデル本体でのGPU推論は未検証。
2026-10-13のQwenのColab A100起動では、Landlock syscallが `Function not implemented` を返して停止したため、GLMにも共通の読み取り専用マウント方式を追加した。
同日のColab CPU runtime（kernel `6.6.122+`）では最終版の `COLAB_PRIVACY_PREFLIGHT_OK` と `COLAB_PRIVACY_LIVE_CHECK_OK` を確認済み。
モデル相当ファイルの読み取り専用mmap、ディスクへの作成・上書きの拒否、RAM一時ファイルの読み書き、継承したディスクログFDの閉鎖、子exec後のcapabilitiesゼロを確認し、検証runtimeを停止した。GDriveとGPUモデル本体はこの検証で使っていない。
固定revisionのMayaを使うローカルCPUモックでは、実Landlock・capabilities制限・ログFD閉鎖を適用してChat Completions APIの往復を確認した。
ローカル環境はswap有効かつ `/dev/shm` が読み取り専用のため、このモック確認だけはホストの事前検査と一時領域を差し替えた。本番ランチャーに迂回オプションはない。
この確認で、固定revisionのMayaサーバーは `/v1/responses` に404を返す互換性問題も判明した。現在はローカルのResponses変換器を通してCodexを接続する。

## 実装の確認状況

`python3 codex/colab-glm/test_framework.py` で109件が通過。
再開ダウンロード、SHA-256不一致、変更済みキャッシュ、Drive保存制約、空き容量、ポート競合、A100/RAMの検査、
変種とcontextの選択（未知の値をビルド・取得前に拒否）、エンジンキャッシュキーの分離、
llama-serverのsm_80ビルドとDriveキャッシュの復元・保存、Mayaのengine restore/saveとconfigの `model_name` 上書き、
両エンジンの起動コマンド（shard・`--alias`・port・context・`--config`）、healthの `/health` + `/props` 判定（ロード中の `max_context 0` を未準備扱い）、
トンネルのポート、`--variant` のColab側起動コマンドへの伝達、同期→停止の順序と失敗時の停止、
`prepare` が全変種の取得と両エンジン生成を exec なしで終えること（単一変種指定では他変種に触れないこと、
port forward とCodex検査を飛ばすこと）までを検証した。
差分ログの重複防止、途中のUTF-8行、ログ切り詰め、正常終了と実際の失敗の区別も検証した。
実行中のColabでMaya-Lの4分割が保存済みであること、同期後のmtime変更により全量SHA-256再確認が発生すること、読取位置の増加（約99MB/s）を確認した。
Drive APIの実空きが約5.12TBだった一方、DriveFSの `disk_usage` はColabの約253GBの一時ディスクを示していた。容量誤判定をDrive APIへ修正し、同じruntimeの準備プロセスへ反映した。
MayaのCUDAビルド・pack作成はユーザーのログで確認済み。無検閲Flashの3分割も取得・SHA-256検証が完了した後、TOOLS=OFFによるllama-serverの対象欠落でビルドが失敗した。
COMMON・TOOLS・SERVERをONへ修正し、固定ソースの実際のCMake設定で「OFF時は対象なし、ON時は対象あり」をローカルで確認した（CUDAコンパイルはこの検査には含まない）。
2026-10-12のユーザーのColab実行ログで、全3変種の `GLM_PREPARE_COMPLETE` と、`full` でのビルド済みllama-serverキャッシュ再利用を確認した。
完了後の正常終了を監視側が `GLM_BOOTSTRAP_FAILED` と表示していた問題は修正済み。
**推論とCodexの実ツール呼び出しは未確認。prepare完了後も、クラウドへの保存はGDrive同期完了のログで確認する。**
