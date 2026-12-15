# overlay-ssl-inplane-benchmark

重ね合わせ（Overlay）計測値の**面内推定**を、自己教師あり学習の **Point Transformer** と **U-Net** で比べる評価アプリです。
Wafer の一部（Shot または Mark）を隠し、残りの計測値から隠した点を推定して、実測との誤差（X・Y 別の RMSE）で比べます。

- 入力：Excel（.xlsx）または ODBC（SQL Server）で取得した SQL の結果
- 画面：Tauri のデスクトップアプリ（中身は HTML 画面）。ブラウザでも同じ画面を使えます
- 計算：Python（PyTorch、CPU で動作）
- 設計メモ：[design.md](design.md)、要件：[requirements.md](requirements.md)、課題：[issues.md](issues.md)

## できること

| 画面 | 内容 |
| --- | --- |
| 1. データ読込 | Excel／ODBC（SQL）／模擬データ。必須項目の有無を確認 |
| 2. 前処理・異常値 | 未計測（Sts≠0）、Wafer 外（r ≥ 150 mm）、重複の平均、異常値の除外。除外点を Wafer Map に × 印で表示 |
| 3. 分割・学習条件 | Wafer／Lot／時系列で学習・検証・テストに分割。比べる条件（下表）を選ぶ |
| 4. 学習状況 | 全体の進み具合、条件ごとの損失・検証 RMSE・学習率・勾配ノルムの推移をリアルタイム表示。中止できる |
| 5. 結果 | テスト Wafer の隠した点での RMSE・MAE・R²、Wafer ごとのばらつき、実測／推定／誤差の Wafer Map、Excel 保存 |

比べる条件（選んだものをすべて組み合わせて順に学習します）

| 項目 | 選択肢 |
| --- | --- |
| 入力パターン | ① Mark 座標＋計測値 ／ ② Shot 中心＋Shot ごとの線形補正6パラ（4点からアプリが計算）／ ③ Shot 中心＋計測値を Mark ごとのチャネルに割当 |
| モデル | Point Transformer ／ U-Net |
| 自己教師あり学習の課題 | Shot を隠す ／ Mark を隠す |
| スキャン方向 | チャネルに入れない ／ 入れる（Direction 1 → +1、2 → −1） |

参考として、学習しない従来法（LUCAS の加法カーネルによるガウス過程回帰。Mark 番号と Scan 方向を考慮し、見えている点に Wafer ごとに当てはめる）も同じ隠し方で評価します。

## 必要な環境

- Python 3.14.5 以上（開発は 3.14.8 で確認）
- 依存ライブラリ（[requirements.txt](requirements.txt) と [pyproject.toml](pyproject.toml) で同じ版に固定）
  numpy 2.5.5、pandas 3.1.2、openpyxl 3.1.5、pyodbc 5.5.0、torch 2.15.0、scipy 1.18.1、fastapi 0.168.0、uvicorn 0.57.0、python-multipart 0.0.34
- ODBC を使う場合：Windows の「ODBC Driver 18 for SQL Server」など
- Tauri 版を自分でビルドする場合だけ：Rust、Node.js、Microsoft C++ Build Tools、WebView2 Runtime（Windows 11 には通常入っています）

## Windows での準備（会社の Windows 11 PC、GPU なし）

PowerShell でこのフォルダに移動して実行します。

```bash
py -3.14 -m venv .venv
```

```bash
.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt -e .
```

CPU 版の PyTorch を先に入れると、ダウンロード量が小さくなります。

## 起動

- **ブラウザで使う**：`start_app.bat` をダブルクリック（画面が既定のブラウザで開きます）
- **Mac・コマンドで起動**：

```bash
.venv/bin/python -m ovl_ssl.server --open
```

- **Tauri 版**：下の「Tauri 版のビルド」で作った exe をこのフォルダ（またはその下）に置いて起動します。
  exe は自動で `.venv` の Python を探して計算サーバーを起動し、画面を表示します。閉じるとサーバーも止まります。

画面は `http://127.0.0.1:8765/` で、PC の外からは接続できません。

## 環境変数

| 名前 | 用途 | 必須 |
| --- | --- | --- |
| `OVL_ODBC_CONN` | ODBC 接続文字列（例：`DRIVER={ODBC Driver 18 for SQL Server};SERVER=…;DATABASE=…;Trusted_Connection=yes;`） | ODBC を使うとき |
| `OVL_APP_DIR` | Tauri 版がプロジェクトフォルダを見つけられないときに指定 | 任意 |
| `OVL_PYTHON` | Tauri 版が使う python.exe を明示するとき | 任意 |

接続文字列やパスワードはソースや画面に書かず、環境変数に設定してください。Windows 認証（`Trusted_Connection=yes`）を推奨します。

## 入力データの項目

Overlay 計測ルールの標準項目です。項目名は大文字・小文字を区別します。

`Wafer, DateTime, shotNo, Direction, Xmm, Ymm, markNo, markXmm, markYmm, measX, measY, StsX, StsY`（任意：`Radius`, `Lot`）

- 座標は mm（Shot 中心は Wafer 中心基準、Mark は Shot 中心基準）、計測値は nm
- `Lot` 列が無い場合は、Wafer ID の最後の「-」より前を Lot とみなします（例：`29N903A14-10` → `29N903A14`）

## 出力

学習が終わると `results/<日時>/` に自動保存します（「Excel に保存」でも保存できます）。

- `results.xlsx`：評価サマリ、Wafer 別 RMSE、学習履歴、テスト点の予測（最初の隠し方）、データ分割、Wafer 集計、除外した異常値、前処理ログ、設定
- `conditions.json`：条件ごとの学習履歴と指標

`results/` は実データを含むため Git には登録しません（.gitignore 済み）。

## Tauri 版のビルド（Windows）

```bash
npm install
```

```bash
npx tauri icon src-tauri/app-icon.png
```

```bash
npx tauri build
```

できた exe（`src-tauri/target/release/`）はプロジェクトフォルダの下にあるので、そのまま起動できます。
配布する場合は、exe とこのフォルダ（`.venv` を作り直したもの）を一緒に置きます。
**この Mac には Rust が無いため、Tauri 版のビルドと起動はまだ確認していません**（[issues.md](issues.md)）。

## テスト

```bash
.venv/bin/python -m pytest -q
```

前処理（Sts・r ≥ 150 mm・重複の平均）、6パラの計算と戻し、異常値の位置の特定、隠し方、入力パターン①②③×モデル×スキャン方向の形と「隠した値が入力に漏れないこと」、分割の重なりなし、小さな実験の一連の流れを確認します（模擬データのみ）。

## 注意事項

- 模擬データは乱数で作ったもので、実データではありません。
- 学習は CPU で行います。① Mark 単位の Point Transformer が最も重く、模擬データ（83 Shot・332 Mark、学習 42 Wafer）で 1 エポック約2〜3秒（この Mac の CPU）でした。条件を増やすと時間は掛け算で増えます。
- 実データ・社内データ・結果ファイルを Git や外部サービスへ送らないでください。
