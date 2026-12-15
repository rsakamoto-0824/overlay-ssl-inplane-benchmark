# 課題・確認事項

## 未確認（実環境で確認が必要）

- [ ] Tauri 版のビルドと起動（この Mac に Rust が無いため未確認）。Windows で `npx tauri build` し、起動・サーバー停止・Excel 保存・ダウンロードを確認する
- [ ] Tauri 版の WebView2 でダウンロードリンク（/api/download）が動くか。動かなくても `results/<日時>/` に保存はされる
- [ ] 会社の Windows 11 で Python 3.14 と PyTorch 2.15（CPU 版）が入るか、社内プロキシの影響
- [ ] ODBC（SQL Server）での取得。実際の SQL・ドライバ名・項目名の大文字小文字
- [ ] 実データでの学習時間（CPU）。① Mark 単位の Point Transformer が最も重い
- [ ] 実データでの異常値判定の妥当性（しきい値 z=4、外周 r ≥ 125 mm の区切り）

## 検討したい改良

- [ ] Point Transformer と U-Net のパラメータ数をそろえる設定（現状は結果表に表示するだけ）
- [ ] 乱数の種を変えた複数回の学習（ばらつきの評価）
- [ ] 学習済みモデルの保存と、別データへの適用（推定だけを行う画面）
- [ ] Mark 数が Shot ごとに違う場合（Wafer 端などで 4 点未満）の扱いの確認。現状は欠けた Mark を NaN として扱う
- [ ] 隠す割合を変えた比較（Shot 数を変えた面内推定の評価）
- [ ] Zernike 分解による成分別の誤差評価
- [ ] 従来法を LUCAS 加法 GPR に替えたので、比較計算をやり直してスライド（docs/slides）を更新する。`docs/slides/_src/build_deck.py` は旧従来法（XY 3次多項式）の結果用のまま

## 完了

- [x] 前処理（Sts、r ≥ 150 mm、重複の平均、異常値、Wafer 除外）
- [x] 入力パターン①②③、スキャン方向チャネル
- [x] Point Transformer、U-Net、Shot／Mark を隠す自己教師あり学習
- [x] 分割（Wafer／Lot／時系列）、学習状況の表示、結果の可視化と Excel 保存
- [x] 自動テスト（API の一連の流れを含む）
- [x] 従来法を LUCAS の加法カーネル GPR（Mark 番号・Scan 方向を考慮）に変更
