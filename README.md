# 重ね合わせ 面内推定の比較（OverlaySSLBenchmark）

バージョン 0.2.0

重ね合わせ（Overlay）の面内推定について、**交互作用を考慮した加法モデルのガウス過程回帰を基準**に、
自己教師あり学習を用いた **U-Net・Masked Autoencoder（MAE）・PointMAE** の回帰を比べるアプリです。
Wafer の一部の Shot だけを計測したとして残りの点を推定し、実測との誤差で比べます。

要件：[requirements.md](requirements.md)、設計：[design.md](design.md)、課題：[issues.md](issues.md)、
模擬データでの結果：[docs/validation/README.md](docs/validation/README.md)

## 画面

| 画面 | できること |
| --- | --- |
| 1. データ読込 | Excel・ODBC（SQL）・模擬データ。以前の比較の結果も開ける |
| 2. 前処理・面内傾向 | 未計測・異常値の処理。Wafer ごと、全 Wafer の平均・標準偏差の面内傾向を表示 |
| 3. 比較の条件 | 手法、標準化の方法、アンサンブル、データ量の評価、計測しない点の決め方、データの分け方、ハイパーパラメータ |
| 4. 学習の収束 | 損失・検証 RMSE・学習率・勾配の推移、収束と過学習の判定、中止 |
| 5. 結果の比較 | 基準との差と検定、計測 Shot 数ごと・半径ごとの誤差、標準化の方法の比較、学習データの量と誤差、アンサンブルの重み、面内傾向の並べ比較、Excel 保存 |

## Windows で使う（Python の導入は不要）

1. GitHub の Actions の「Windows 版のビルドと確認」を開き、Artifacts の `OverlaySSLBenchmark-Windows` をダウンロードして展開します（保存期間は14日。切れたときは「Run workflow」で作り直せます）。
2. `OverlaySSLBenchmark_0.2.0_x64-setup.exe` を実行します。管理者の権限は不要です。
   署名がないため「Windows によって PC が保護されました」と出ることがあります。会社の PC では、社内のルールで実行してよいかを先に確認してください。
3. スタートメニューから起動します。初回は計算の準備に時間がかかります。

結果とログは `ドキュメント\OverlaySSLBenchmark` に保存します。画面は PC の中だけで動き、データを外部へ送りません。

### 実際のデータで検証する手順

1. 「1. データ読込」で Excel か ODBC を選びます。**全 Shot 計測など、1 Wafer の計測点が多いデータ**が必要です（隠した点の実測と比べるため）。学習する手法には、できるだけ多くの Wafer を用意します（模擬データでは、単独で基準を上回るのに MAE・PointMAE で 125 枚、U-Net で 500 枚が必要でした。実データの必要枚数は「データ量の評価」で確かめます）。
2. 「2. 前処理・面内傾向」で、除外した点と面内傾向が妥当かを見ます。
3. 「3. 比較の条件」で、データの分け方を「Lot ごと」か「日時の順」にします。**「Wafer ごとにランダム」は同じ Lot が学習とテストに分かれるため、実際より良い結果になりがちです。**
4. まず「短時間の設定」で最後まで動くかを確かめ、次に「標準の設定」で実行します。
5. 「4. 学習の収束」で「未収束」の手法があれば、最大エポックを増やしてやり直します。
6. 「5. 結果の比較」で、基準との差と、誤差の大きい場所を見ます。

## 入力データの項目

`Wafer, DateTime, shotNo, Direction, Xmm, Ymm, markNo, markXmm, markYmm, measX, measY, StsX, StsY`（任意：`Radius`, `Lot`）

- 大文字・小文字を区別します。座標は mm（Shot 中心は Wafer 中心基準、Mark は Shot 中心基準）、計測値は nm です。
- `Lot` が無い場合は、Wafer ID の最後の「-」より前を Lot とみなします（例：`29N903A14-10` → `29N903A14`）。
- 形を確かめたいときは、模擬データの「同じ内容を Excel に保存」を使ってください。

## ODBC の接続

どちらかを使います。接続文字列やパスワードは、画面・ソース・文書に書かないでください。

- **データソース（DSN）**：Windows の「ODBC データ ソース（64 ビット）」で登録した名前を、画面で選びます。Windows 認証で接続します。
- **環境変数 `OVL_ODBC_CONN`**：接続文字列を設定します（例：`DRIVER={ODBC Driver 18 for SQL Server};SERVER=…;DATABASE=…;Trusted_Connection=yes;`）。

SQL は SELECT などの参照だけを使い、参照だけの権限のアカウントで接続してください。

## ハイパーパラメータの目安

| 困ったこと | 変える項目 |
| --- | --- |
| 「未収束」と出る | 事前学習のエポック、回帰の最大エポックを増やす |
| 学習の損失だけが下がる（過学習） | 水増しの強さ・重み減衰を上げる、次元・チャネルを小さくする、Wafer を増やす |
| 時間がかかりすぎる | 手法を減らす、エポック・テストの隠し方の数を減らす。PointMAE が最も重い |
| 結果が偶然かどうか確かめたい | 「学習の繰り返し」を 3 以上にし、「種によるぶれ」と基準との差を比べる |
| 学習 Wafer が数百枚以上ある | 事前学習・回帰のエポックか「1エポックの Wafer の上限」を増やす。模擬データの 2000 枚では、学習の回数を 3 倍にすると誤差がさらに 5〜7% 下がった |
| 学習データを増やすと良くなるか見たい | 「学習 Wafer 数の一覧」に、例えば 35, 70, 140 と並べる（1つごとに学習が1回ずつ増える） |
| 計測点数を変えたときを見たい | 「比べる割合の一覧」に割合を並べる |
| 実際の計測計画で比べたい | 「計測Shotを固定」を選び、「計測する shotNo」を入れる |
| ガウス過程回帰の最適化が「一部未収束」 | 「最適化のやり直し」を増やす |

## 環境変数（どれも任意）

| 名前 | 用途 |
| --- | --- |
| `OVL_ODBC_CONN` | ODBC の接続文字列 |
| `OVL_RESULTS_DIR` | 結果の保存先を変える |
| `OVL_APP_DIR`・`OVL_PYTHON` | 開発版の Tauri が使うフォルダ・Python を指定する |

## 開発用：Python で動かす

- Python 3.14.5 以上（開発は 3.14.8）
- numpy 2.5.5、pandas 3.1.2、openpyxl 3.1.5、pyodbc 5.5.0、torch 2.15.0、scipy 1.18.1、fastapi 0.168.0、uvicorn 0.57.0、python-multipart 0.0.34（[requirements.txt](requirements.txt) と [pyproject.toml](pyproject.toml) で同じ版に固定）

```bash
python3.14 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt -e .
```

```bash
.venv/bin/python -m ovl_ssl.server --open
```

Windows では `.venv\Scripts\python.exe` に読み替えます（準備のあとは `start_app.bat` でも起動できます）。画面は `http://127.0.0.1:8765/` で、PC の外からは接続できません。

テスト：

```bash
.venv/bin/python -m pytest -q
```

模擬データの比較検証のやり直し（結果はアプリの「保存した結果を開く」で表示できます）：

```bash
.venv/bin/python docs/validation/run_demo_comparison.py --shared 0.5 0 0.9 --scratch-at 0.5 --norms position_mean
```

標準化の方法の検証：

```bash
.venv/bin/python docs/validation/run_demo_comparison.py --name demo_normalization --shared 0.5 --norms global position_mean position wafer
```

学習データの量を変えた検証（最大 2000 枚）：

```bash
.venv/bin/python docs/validation/run_demo_comparison.py --name demo_data_size --shared 0.5 --wafers 2120 --train-wafers 2000 --curve 60 125 250 500 1000 --pretrain-epochs 200 --epochs 150 --epoch-wafers 400 --batch-size 16 --norms position_mean
```

学習の回数を 3 倍にした確認：

```bash
.venv/bin/python docs/validation/run_demo_comparison.py --name demo_data_size_long --shared 0.5 --wafers 2120 --train-wafers 2000 --curve 500 --pretrain-epochs 600 --epochs 450 --epoch-wafers 400 --batch-size 16 --norms position_mean
```

標準の設定の所要時間の目安（学習 105 枚、M1 の Mac で GPU 使用）は、3手法で約30〜40分です。GPU のない PC ではこれより長くかかります。

## Windows 版のビルド

PR を出すか、GitHub Actions の「Windows 版のビルドと確認」を手動で実行すると、自動でビルドと動作確認を行います。
手元の Windows で作る場合は、Rust・Node.js・Microsoft C++ Build Tools を入れ、[.github/workflows/windows-app.yml](.github/workflows/windows-app.yml) と同じ順に実行します。

## 注意

- 模擬データは乱数で作ったもので、結果は「共通する傾向の割合」などの仮定で大きく変わります。実際のラインでの優劣は、実データで確かめてください。
- 実データ・社内データ・結果ファイルを Git や外部サービスへ送らないでください（`results/`・`data/`・`*.xlsx` は Git の対象外）。
- `docs/slides/` は 2026-12-15 時点の旧い比較（Point Transformer と U-Net、従来法は別の手法）の資料で、今の結果とは条件が違います。
