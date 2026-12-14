"""比較結果（run_benchmark.py の出力）からスライド HTML を組み立てる。

使い方: python build_deck.py <result.pkl> <SlideOps の template.html> <出力 HTML>
数値はすべて result.pkl から計算して埋め込む（手で書き写さない）。
"""

from __future__ import annotations

import math
import pickle
import re
import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import svg_charts as sc  # noqa: E402
from ovl_ssl import demo_data, experiment  # noqa: E402

REP = {"mark": "①Mark", "shot6": "②6パラ", "shotch": "③Mark別ch"}
REP_LONG = {"mark": "① Mark 座標＋計測値", "shot6": "② Shot 中心＋線形6パラ", "shotch": "③ Shot 中心＋Mark 別チャネル"}
MODEL = {"point_transformer": "PT", "unet": "U-Net"}
MODEL_LONG = {"point_transformer": "Point Transformer", "unet": "U-Net"}
MASK = {"shot": "Shot を隠す", "mark": "Mark を隠す"}
MODEL_COLOR = {"point_transformer": sc.COLOR_PT, "unet": sc.COLOR_UNET}
BOOT_SAMPLES = 2000
BOOT_SEED = 0
MAP_SCALE_TRUTH_MM = 22.0
MAP_SCALE_ERROR_MM = 28.0
MAP_SIZE_PX = 360
SNIPPET_DEDENT = 20


def short_label(row) -> str:
    scan = "＋スキャン" if row["use_scan"] else ""
    return f"{REP[row['representation']]}・{MODEL[row['model']]}{scan}"


def load(pkl: Path):
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    return d["result"], d["dataset"]


def boot_diff(points: pd.DataFrame, wafers, a: str, b: str, rng) -> tuple[float, float, float]:
    """テスト Wafer を復元抽出して、RMSE（X・Y 平均）の差 a − b の 95% 区間。"""
    groups = {c: {w: g for w, g in df.groupby("Wafer")} for c, df in points[points.condition.isin([a, b])].groupby("condition")}

    def rmse(parts):
        df = pd.concat(parts)
        return np.mean([np.sqrt(np.mean(df[df.axis == ax].error_nm ** 2)) for ax in "XY"])

    diffs = []
    for _ in range(BOOT_SAMPLES):
        ws = rng.choice(wafers, len(wafers))
        diffs.append(rmse([groups[a][w] for w in ws]) - rmse([groups[b][w] for w in ws]))
    lo, mid, hi = np.percentile(diffs, [2.5, 50, 97.5])
    return lo, mid, hi


def baseline_on_val(result, ds) -> dict[str, float]:
    """学習曲線の参考線：検証 Wafer・検証と同じ隠し方で従来法の RMSE。"""
    t = result.settings["train"]
    idx = [int(np.nonzero(ds.wafers["Wafer"].to_numpy() == w)[0][0]) for w in result.split["val"]]
    part = ds.subset(np.array(idx))
    norm = experiment.Normalizer(np.array(result.normalizer["mean_nm"]), np.array(result.normalizer["std_nm"]))
    _, valid, _ = (lambda v: (v[0], v[1], None))(norm.to_tensor(part.values))
    out = {}
    for mode in result.settings["mask_modes"]:
        hiddens = experiment.fixed_hidden(valid, mode, t["mask_ratio"], experiment.VAL_REPEATS,
                                          t["seed"] + experiment.VAL_SEED_OFFSET)
        sq, n = np.zeros(2), np.zeros(2)
        for h in hiddens:
            pred = experiment.baseline_predict(part, norm, h)
            hn = h.numpy()
            err = np.where(hn, (pred - part.values) ** 2, 0.0)
            sq += np.nansum(err, axis=(0, 1, 2))
            n += hn.sum(axis=(0, 1, 2))
        out[mode] = float(np.sqrt(sq / n).mean())
    return out


def table(headers, rows, aligns=None) -> str:
    aligns = aligns or ["left"] + ["right"] * (len(headers) - 1)
    th = "".join(f'<th style="text-align:{a}">{h}</th>' for h, a in zip(headers, aligns))
    body = "".join("<tr>" + "".join(f'<td style="text-align:{a}">{c}</td>' for c, a in zip(r, aligns)) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def build(result, ds, template: str, snippet_attrs: str, snippet_html: str) -> str:
    s = result.summary.copy()
    s["label"] = s.apply(lambda r: "従来法（XY3次＋Mark Offset）" if r["model"] == experiment.BASELINE_NAME else short_label(r), axis=1)
    models = s[s.model != experiment.BASELINE_NAME].copy()
    base = s[s.model == experiment.BASELINE_NAME].set_index("mask_mode")["rmse_mean_nm"]
    log = ds.log
    test_wafers = result.split["test"]
    n_split = {k: len(v) for k, v in result.split.items()}
    t = result.settings["train"]
    rng = np.random.default_rng(BOOT_SEED)
    pts = result.points

    def cond(rep, model, mask, scan):
        return f"{rep}|{model}|{mask}|{'scan' if scan else 'noscan'}"

    def val(c):
        return float(s.loc[s.condition == c, "rmse_mean_nm"].iloc[0])

    shot_rows = s[s.mask_mode == "shot"].sort_values("rmse_mean_nm")
    mark_rows = s[s.mask_mode == "mark"].sort_values("rmse_mean_nm")
    best_shot = shot_rows[shot_rows.model != experiment.BASELINE_NAME].iloc[0]
    best_mark = mark_rows[mark_rows.model != experiment.BASELINE_NAME].iloc[0]
    noise = demo_data.NOISE_NM

    # ---- 差の区間（Wafer の復元抽出） ----
    pairs = [
        (best_shot.condition, "baseline_poly3|shot", "最良 − 従来法（Shot を隠す）"),
        (best_mark.condition, "baseline_poly3|mark", "最良 − 従来法（Mark を隠す）"),
        (best_shot.condition, shot_rows[shot_rows.model != experiment.BASELINE_NAME].iloc[1].condition, "1位 − 2位（Shot）"),
        (best_shot.condition, shot_rows[shot_rows.model != experiment.BASELINE_NAME].iloc[2].condition, "1位 − 3位（Shot）"),
        (cond("mark", "point_transformer", "shot", True), cond("mark", "point_transformer", "shot", False), "①PT：スキャンあり − なし"),
        (cond("mark", "unet", "shot", True), cond("mark", "unet", "shot", False), "①U-Net：スキャンあり − なし"),
        (cond("shot6", "point_transformer", "shot", True), "baseline_poly3|shot", "②PT＋スキャン − 従来法"),
    ]
    boots = [(lbl, a, b, *boot_diff(pts, np.array(test_wafers), a, b, rng)) for a, b, lbl in pairs]
    gap_best = boots[0][4]

    def lbl_of(c):
        return s.loc[s.condition == c, "label"].iloc[0]

    # ---- ランキング図 ----
    def rank_rows(rows):
        out = []
        for _, r in rows.iterrows():
            color = sc.COLOR_BASE if r.model == experiment.BASELINE_NAME else MODEL_COLOR[r.model]
            out.append({"label": r.label, "value": r.rmse_mean_nm, "color": color})
        return out
    x_max = max(s.rmse_mean_nm) * 1.12
    svg_rank_shot = sc.hbar(rank_rows(shot_rows), width=590, height=470, x_max=x_max, label_w=210,
                            title="Shot を隠す", ref_value=base["shot"], ref_label="従来法")
    svg_rank_mark = sc.hbar(rank_rows(mark_rows), width=590, height=470, x_max=x_max, label_w=210,
                            title="Mark を隠す", ref_value=base["mark"], ref_label="従来法")

    # ---- 入力パターン×モデル×スキャン ----
    piv = models.groupby(["representation", "model", "use_scan"]).rmse_mean_nm.mean().unstack()
    best_cell = piv.min().min()
    rep_rows = []
    for rep in ["mark", "shot6", "shotch"]:
        for model in ["point_transformer", "unet"]:
            v0, v1 = piv.loc[(rep, model), False], piv.loc[(rep, model), True]
            cell = lambda v: f"<b>{v:.2f}</b>" if abs(v - best_cell) < 1e-9 else f"{v:.2f}"
            rep_rows.append([REP_LONG[rep], MODEL_LONG[model], cell(v0), cell(v1), f"{v1 - v0:+.2f}"])
    rep_mean = models.groupby("representation").rmse_mean_nm.mean()

    # ---- スキャン方向の効果（差の点図） ----
    scan_groups = []
    for rep in ["mark", "shot6", "shotch"]:
        for model in ["point_transformer", "unet"]:
            vals = []
            for mask, shape in (("shot", 0), ("mark", 1)):
                d = val(cond(rep, model, mask, True)) - val(cond(rep, model, mask, False))
                vals.append((d, MODEL_COLOR[model], mask))
            scan_groups.append({"label": f"{REP[rep]}・{MODEL[model]}", "values": vals})
    svg_scan = sc.dot_pairs(scan_groups, width=640, height=330, x_label="スキャン方向ありの RMSE − なしの RMSE（nm、負＝改善）")

    # ---- 隠し方の違い ----
    mask_groups = []
    for rep in ["mark", "shot6", "shotch"]:
        for model in ["point_transformer", "unet"]:
            vals = [(val(cond(rep, model, "mark", sc_)) - val(cond(rep, model, "shot", sc_)), MODEL_COLOR[model], "")
                    for sc_ in (False, True)]
            mask_groups.append({"label": f"{REP[rep]}・{MODEL[model]}", "values": vals})
    svg_mask = sc.dot_pairs(mask_groups, width=640, height=330, x_label="Mark を隠す RMSE − Shot を隠す RMSE（nm）")
    mask_mean = models.groupby("mask_mode").rmse_mean_nm.mean()
    mask_diffs = [v for g in mask_groups for v, _, _ in g["values"]]
    n_shot_better = sum(d > 0 for d in mask_diffs)
    mask_absmax = max(abs(d) for d in mask_diffs)

    # ---- 学習曲線 ----
    base_val = baseline_on_val(result, ds)
    hist = {c["key"]: c for c in result.conditions}
    panels = []
    for rep in ["mark", "shot6", "shotch"]:
        for model in ["point_transformer", "unet"]:
            c = hist[cond(rep, model, "shot", True)]
            h = c["history"]
            panels.append({
                "title": f"{REP[rep]}・{MODEL_LONG[model]}（{len(h)} エポックで終了）",
                "series": [("検証", MODEL_COLOR[model], [(r["epoch"], (r["val_rmse_x_nm"] + r["val_rmse_y_nm"]) / 2) for r in h])],
                "ref": base_val["shot"], "best": c["best_epoch"],
            })
    svg_curves = sc.small_lines(panels, cols=3, width=1120, height=340, y_max=3.0, y_min=1.0)
    capped = int((models.best_epoch >= t["epochs"] - 5).sum())

    # ---- Wafer Map ----
    best_key = best_shot.condition
    pw = result.per_wafer
    pw = pw.assign(m=(pw.rmse_x_nm + pw.rmse_y_nm) / 2)
    pb = pw[pw.condition == best_key].sort_values("m").reset_index(drop=True)
    wafer = pb.loc[len(pb) // 2, "Wafer"]
    w_test = test_wafers.index(wafer)
    w_all = int(np.nonzero(ds.wafers["Wafer"].to_numpy() == wafer)[0][0])
    xy = ds.mark_xy.reshape(-1, 2)
    truth = ds.values[w_all].reshape(-1, 2)
    m_best = result.maps[best_key]
    m_base = result.maps["baseline_poly3|shot"]
    hidden = m_best["hidden"][w_test].reshape(-1, 2).any(axis=1)
    pred_best = m_best["pred"][w_test].reshape(-1, 2)
    pred_base = m_base["pred"][w_test].reshape(-1, 2)
    err_best = pred_best - truth
    err_base = pred_base - truth
    max_truth = np.nanmax(np.hypot(truth[:, 0], truth[:, 1]))
    k_truth = MAP_SCALE_TRUTH_MM / max_truth
    max_err = np.nanmax(np.hypot(*np.where(hidden[:, None], err_base, np.nan).T))
    k_err = MAP_SCALE_ERROR_MM / max_err
    bar_truth = sc.nice_ticks(0, max_truth / 2, 2)[1]
    bar_err = sc.nice_ticks(0, max_err / 2, 2)[1]

    def err_rmse(e):
        sel = e[hidden]
        return np.mean([np.sqrt(np.nanmean(sel[:, a] ** 2)) for a in range(2)])

    maps = [
        sc.wafer_quiver(xy[:, 0], xy[:, 1], truth[:, 0], truth[:, 1], hidden, k_truth, size=MAP_SIZE_PX,
                        title="実測（橙＝隠した点）", scale_bar_nm=bar_truth),
        sc.wafer_quiver(xy[:, 0], xy[:, 1], err_best[:, 0], err_best[:, 1], hidden, k_err, size=MAP_SIZE_PX,
                        title=f"誤差：{lbl_of(best_key)}（{err_rmse(err_best):.2f} nm）", only_hidden=True, scale_bar_nm=bar_err),
        sc.wafer_quiver(xy[:, 0], xy[:, 1], err_base[:, 0], err_base[:, 1], hidden, k_err, size=MAP_SIZE_PX,
                        title=f"誤差：従来法（{err_rmse(err_base):.2f} nm）", only_hidden=True, scale_bar_nm=bar_err),
    ]

    # ---- 計算コスト ----
    cost = models.groupby(["representation", "model"]).agg(params=("parameters", "first"), sec=("train_seconds", "mean"),
                                                            ep=("best_epoch", "mean")).reset_index()
    cost_rows = [[REP_LONG[r.representation], MODEL_LONG[r.model], f"{int(r.params):,}", f"{r.sec:.0f}", f"{r.ep:.0f}"]
                 for r in cost.itertuples()]
    total_sec = models.train_seconds.sum()

    # ---- スライド本体 ----
    gap_txt = f"{-boots[0][4]:.2f}"
    gap_pct = -boots[0][4] / base["shot"]
    sec = models.groupby(["representation", "model"]).train_seconds.mean().unstack()
    speed = (sec["point_transformer"] / sec["unet"])
    speed_txt = f"{speed.min():.0f}〜{speed.max():.0f}"
    unet_sec = models[models.model == "unet"].train_seconds
    pt_mark_min = sec.loc["mark", "point_transformer"] / 60
    ep_mean = models.groupby("model").best_epoch.mean()
    capped_pt = int(((models.best_epoch >= t["epochs"] - 5) & (models.model == "point_transformer")).sum())
    capped_unet = int(((models.best_epoch >= t["epochs"] - 5) & (models.model == "unet")).sum())
    out_big = int(((ds.outliers.value_nm.abs() > demo_data.OUTLIER_SIZE_NM * 0.6) & (ds.outliers.axis == "X")).sum())
    ci_txt = f"{-boots[0][5]:.2f}〜{-boots[0][3]:.2f}"
    slides = []

    slides.append(f"""
    <!-- 0: TITLE -->
    <section class="slide title-slide">
      <div class="logo-row"><span class="tag tag-new">overlay-ssl-inplane-benchmark</span><span class="tag tag-existing">模擬データ・{len(models)}条件</span></div>
      <h1>Overlay 面内推定の比較<br><span class="grad">Point Transformer と U-Net</span></h1>
      <p class="subtitle">自己教師あり学習（隠した点を当てる）で、入力パターン①②③・隠し方・スキャン方向を総当たりで比べた結果</p>
      <p class="small muted" style="margin-top:26px;">乱数で作った模擬データ {log['wafers_used']} Wafer による検証 · 実データではありません</p>
    </section>""")

    slides.append(f"""
    <!-- 1: CONCLUSION -->
    <section class="slide">
      <div class="kicker">結論</div>
      <h2>学習した手法は従来法より約 {gap_txt} nm 小さい誤差で推定できた</h2>
      <div class="body">
        <div class="stat-row">
          <div class="stat"><span class="num">{best_shot.rmse_mean_nm:.2f} nm</span><span class="lbl">最良（{escape(best_shot.label)}、Shot を隠す）</span></div>
          <div class="stat"><span class="num">{base['shot']:.2f} nm</span><span class="lbl">従来法（XY3次＋Mark Offset）</span></div>
          <div class="stat"><span class="num">{noise:.1f} nm</span><span class="lbl">模擬データのノイズ（これ以下にはならない）</span></div>
        </div>
        <div class="cols-2">
          <div class="card tint-accent"><h3>言えること</h3><ul class="small">
            <li>上位は <b>③ Mark 別チャネル</b> と <b>① Mark 単位</b>。② 6パラは従来法と同程度</li>
            <li><b>Point Transformer はスキャン方向チャネルが必須</b>（入れると ① で {-boots[4][4]:.2f} nm 改善）</li>
            <li><b>U-Net はスキャン方向がなくても上位</b>で、学習も {speed_txt} 倍速い</li>
          </ul></div>
          <div class="card tint-warn"><h3>言えないこと</h3><ul class="small">
            <li>上位3条件の順位（差は {abs(boots[2][4]):.2f}〜{abs(boots[3][4]):.2f} nm、区間が 0 をまたぐ）</li>
            <li>実データでも同じ順位になるか（模擬データの作り方に依存）</li>
            <li>乱数の種を変えたときのばらつき（1回の学習のみ）</li>
          </ul></div>
        </div>
      </div>
      <aside class="notes">差の区間はテスト {n_split['test']} Wafer の復元抽出（{BOOT_SAMPLES}回）による 95% 区間。最良 − 従来法は {ci_txt} nm の改善。</aside>
    </section>""")

    slides.append(f"""
    <!-- 2: WHAT WE COMPARED -->
    <section class="slide">
      <div class="kicker">比べたもの</div>
      <h2>4つの要素を総当たりした {len(models)} 条件と、学習しない従来法</h2>
      <div class="body">
        {table(["要素", "選択肢", "補足"], [
            ["入力パターン", "① Mark 座標＋計測値<br>② Shot 中心＋線形6パラ（Tx, Ty, Mx, My, Rx, Ry）<br>③ Shot 中心＋計測値を Mark 別チャネルへ", "② は 4 点からアプリが最小二乗で計算し、推定後に Mark 位置へ戻す"],
            ["モデル", "Point Transformer ／ U-Net", "PT は近い 16 点との注意、U-Net は Shot 格子（① は Mark 格子）の畳み込み"],
            ["隠し方（課題）", "Shot を丸ごと隠す ／ Mark を隠す", f"有効な Shot または Mark の {t['mask_ratio']:.0%} を隠して当てる"],
            ["スキャン方向", "チャネルなし ／ あり", "Direction 1 → +1、2 → −1"],
            ["従来法（参考）", "XY 3次多項式＋Mark 番号ごとの Offset", "見えている点に Wafer ごとに当てはめる。スキャン方向の項は持たない"],
        ], ["left", "left", "left"])}
        <p class="small muted" style="margin:0;">どの条件も最終的に Mark 単位の値に戻し、隠した点の実測値との RMSE（X・Y 別、表示は X・Y の平均）で比べる。</p>
      </div>
    </section>""")

    slides.append(f"""
    <!-- 3: DEMO DATA -->
    <section class="slide">
      <div class="kicker">模擬データ</div>
      <h2>面内傾向・Shot 内線形・Mark Offset・スキャン方向の差にノイズを足した</h2>
      <div class="body">
        <div class="tag tag-existing" style="align-self:flex-start;">src/ovl_ssl/demo_data.py</div>
        <pre class="code small" style="margin:0;" {snippet_attrs}>{snippet_html}</pre>
        <div class="cols-3">
          <div class="card"><p class="small" style="margin:0;"><b>規模：</b>{log['wafers']} Wafer（10 Wafer × {log['wafers'] // 10} Lot）、{log['shots']} Shot、Shot あたり {log['marks_per_shot']} Mark、Shot 26 × 33 mm</p></div>
          <div class="card"><p class="small" style="margin:0;"><b>Lot ごとに共通：</b>面内係数、Shot 内の倍率・回転、Mark Offset（σ 1.5 nm）、スキャン方向の差（σ 1.5 nm）</p></div>
          <div class="card"><p class="small" style="margin:0;"><b>汚し：</b>ノイズ σ {noise} nm、外れ値 {demo_data.OUTLIER_RATE:.1%}（±{demo_data.OUTLIER_SIZE_NM:.0f} nm、X のみ）、未計測 {demo_data.MISSING_RATE:.1%}、重複 {demo_data.DUPLICATE_RATE:.1%}</p></div>
        </div>
        <p class="small muted" style="margin:0;">スキャン方向は Shot の列ごとに交互（1, 2, 1, …）。計測値の標準偏差は X {np.nanstd(ds.values[..., 0]):.1f} nm、Y {np.nanstd(ds.values[..., 1]):.1f} nm。</p>
      </div>
    </section>""")

    slides.append(f"""
    <!-- 4: METHOD -->
    <section class="slide">
      <div class="kicker">評価の方法</div>
      <h2>同じ Wafer・同じ隠し方で全条件を評価した</h2>
      <div class="body" style="justify-content:center;gap:4px;">
        <div class="flow">
          <div class="flow-box"><div class="t">前処理</div><div class="d">Sts・r ≥ 150 mm・重複・異常値</div></div>
          <div class="flow-arrow">→</div>
          <div class="flow-box"><div class="t">Wafer 単位で分割</div><div class="d">学習 {n_split['train']} ／ 検証 {n_split['val']} ／ テスト {n_split['test']}</div></div>
          <div class="flow-arrow">→</div>
          <div class="flow-box accent"><div class="t">自己教師あり学習</div><div class="d">毎回ランダムに {t['mask_ratio']:.0%} を隠し、隠した点の二乗誤差を最小化</div></div>
        </div>
        <div class="flow" style="justify-content:flex-end;padding-right:12%;"><div class="flow-vert-arrow">↓</div></div>
        <div class="flow">
          <div class="flow-box"><div class="t">比較</div><div class="d">RMSE・MAE・R²（X・Y 別）、Wafer ごとの RMSE、差の 95% 区間</div></div>
          <div class="flow-arrow">←</div>
          <div class="flow-box"><div class="t">テスト</div><div class="d">固定した隠し方 {t['eval_repeats']} 通り × {n_split['test']} Wafer。全条件で同じ乱数</div></div>
          <div class="flow-arrow">←</div>
          <div class="flow-box"><div class="t">打ち切り</div><div class="d">最大 {t['epochs']} エポック、検証 RMSE が {t['patience']} 回改善しなければ終了</div></div>
        </div>
        <p class="small muted" style="text-align:center;margin-top:18px;">学習率 {t['learning_rate']}、バッチ {t['batch_size']}、AdamW、乱数の種 {t['seed']}（1回のみ）</p>
      </div>
    </section>""")

    slides.append(f"""
    <!-- 5: PREPROCESS -->
    <section class="slide">
      <div class="kicker">前処理の結果</div>
      <h2>外れ値 {log['outlier_points']} 点を除き、{log['wafers_used']} Wafer すべてを使った</h2>
      <div class="body">
        <div class="stat-row">
          <div class="stat"><span class="num">{log['input_rows']:,}</span><span class="lbl">入力行数</span></div>
          <div class="stat"><span class="num">{log['invalid_status_x']} ／ {log['invalid_status_y']}</span><span class="lbl">未計測 X ／ Y（Sts≠0）</span></div>
          <div class="stat"><span class="num">{log['outside_wafer_rows']:,}</span><span class="lbl">r ≥ 150 mm で除外</span></div>
          <div class="stat"><span class="num">{log['duplicate_rows_merged']}</span><span class="lbl">重複を平均した行</span></div>
          <div class="stat"><span class="num">{log['outlier_points']}</span><span class="lbl">異常値として除外</span></div>
        </div>
        <div class="cols-2">
          <div class="card"><h3>異常値の判定</h3><p class="small" style="margin:0;">同じ Mark 番号の近い 8 Shot の中央値との差を頑健 z（中央値と MAD）で評価し、|z| &gt; 4 を除外。外周（r ≥ 125 mm）と内側でばらつきを別々に見積もる。</p></div>
          <div class="card"><h3>なぜこの方法か</h3><p class="small" style="margin:0;">4 点計測では Shot 内 6 パラの残差の自由度が X・Y それぞれ 1 しかなく、外れた 1 点の影響が 4 点に同じ大きさで散るため、位置を特定できない。</p></div>
        </div>
        <p class="small muted" style="margin:0;">模擬データに入れた外れ値は X のみ約 {demo_data.OUTLIER_RATE:.1%}。除外した {log['outlier_points']} 点のうち {out_big} 点が X の ±{demo_data.OUTLIER_SIZE_NM * 0.6:.0f} nm 超（入れた外れ値に相当）。</p>
      </div>
    </section>""")

    slides.append(f"""
    <!-- 6: RANKING -->
    <section class="slide">
      <div class="kicker">全条件の結果</div>
      <h2>上位はどちらの課題でも ① と ③、② は従来法と同程度</h2>
      <div class="cols-2" style="gap:12px;">
        <div class="img-wrap">{svg_rank_shot}</div>
        <div class="img-wrap">{svg_rank_mark}</div>
      </div>
      <p class="caption" style="margin-top:2px;">テスト {n_split['test']} Wafer・隠し方 {t['eval_repeats']} 通りの RMSE（X・Y の平均）。<span style="color:{sc.COLOR_PT}">■</span> Point Transformer　<span style="color:{sc.COLOR_UNET}">■</span> U-Net　<span style="color:{sc.COLOR_BASE}">■</span> 従来法</p>
    </section>""")

    boot_rows = [[escape(l), f"{mid:+.3f}", f"{lo:+.3f} 〜 {hi:+.3f}", "差あり" if (hi < 0 or lo > 0) else "区別できない"]
                 for l, a, b, lo, mid, hi in boots]
    slides.append(f"""
    <!-- 7: SIGNIFICANCE -->
    <section class="slide">
      <div class="kicker">差の確からしさ</div>
      <h2>従来法との差ははっきりしているが、上位どうしの順位は決められない</h2>
      <div class="body">
        {table(["比べたもの（a − b、nm）", "差の中央値", "95% 区間", "判定"], boot_rows, ["left", "right", "right", "left"])}
        <p class="small muted" style="margin:0;">テスト {n_split['test']} Wafer を復元抽出して RMSE（X・Y 平均）の差を {BOOT_SAMPLES} 回計算。負の値は a のほうが誤差が小さいことを表す。学習の乱数のばらつきは含まない。</p>
      </div>
    </section>""")

    slides.append(f"""
    <!-- 8: REPRESENTATION x MODEL -->
    <section class="slide">
      <div class="kicker">入力パターン × モデル</div>
      <h2>① と ③ が良く、② は Shot 内の線形成分しか表せないぶん不利</h2>
      <div class="body">
        {table(["入力パターン", "モデル", "スキャンなし", "スキャンあり", "差"], rep_rows, ["left", "left", "right", "right", "right"])}
        <div class="cols-2">
          <div class="card"><p class="small" style="margin:0;"><b>② が伸びない理由：</b>6 パラは Shot 内の並進・倍率・回転だけを表す。模擬データの Mark Offset（Mark ごとの一定のずれ）は 6 パラに乗らないため、推定値を Mark 位置に戻しても残る。</p></div>
          <div class="card"><p class="small" style="margin:0;"><b>平均（4 条件）：</b>① {rep_mean['mark']:.2f} nm、② {rep_mean['shot6']:.2f} nm、③ {rep_mean['shotch']:.2f} nm。値は隠し方 2 種の平均 RMSE（nm）。太字が最小。</p></div>
        </div>
      </div>
    </section>""")

    slides.append(f"""
    <!-- 9: SCAN DIRECTION -->
    <section class="slide">
      <div class="kicker">スキャン方向チャネル</div>
      <h2>Point Transformer はスキャン方向で大きく改善し、U-Net はほぼ変わらない</h2>
      <div class="cols-2 fill" style="grid-template-columns:3fr 2fr;">
        <div class="img-wrap">{svg_scan}</div>
        <div class="col" style="justify-content:center;">
          <div class="card"><p class="small" style="margin:0;"><b>PT：</b>① で {-boots[4][4]:.2f} nm 改善（区間 {-boots[4][5]:.2f}〜{-boots[4][3]:.2f}）。近い点だけを見るため、列ごとに交互のずれを位置から読み取れない。</p></div>
          <div class="card"><p class="small" style="margin:0;"><b>U-Net：</b>① で {-boots[5][4]:.2f} nm（区間が 0 をまたぐ）。格子の畳み込みが、隣の列との交互のパターンを見えている点から拾っている可能性がある（仮説。未検証）。</p></div>
          <p class="small muted" style="margin:0;">各行の上の点＝Shot を隠す、下の点＝Mark を隠す。<span style="color:{sc.COLOR_PT}">●</span> PT <span style="color:{sc.COLOR_UNET}">●</span> U-Net</p>
        </div>
      </div>
    </section>""")

    slides.append(f"""
    <!-- 10: MASK MODE -->
    <section class="slide">
      <div class="kicker">隠し方の違い</div>
      <h2>Shot を隠しても Mark を隠しても、モデルの順位はほぼ同じ</h2>
      <div class="cols-2 fill" style="grid-template-columns:3fr 2fr;">
        <div class="img-wrap">{svg_mask}</div>
        <div class="col" style="justify-content:center;">
          <div class="stat-row">
            <div class="stat"><span class="num">{mask_mean['shot']:.2f}</span><span class="lbl">Shot を隠す（{len(models) // 2} 条件平均、nm）</span></div>
            <div class="stat"><span class="num">{mask_mean['mark']:.2f}</span><span class="lbl">Mark を隠す（同）</span></div>
          </div>
          <div class="card"><p class="small" style="margin:0;">従来法は Mark を隠すほうが {base['shot'] - base['mark']:.2f} nm 小さい（同じ Shot の残りの Mark が見えるため）。学習した手法は逆に {n_shot_better} / {len(models) // 2} 条件で Shot を隠すほうが小さく、差は ±{mask_absmax:.2f} nm 以内。</p></div>
          <p class="small muted" style="margin:0;">各行の上の点＝スキャン方向なし、下の点＝あり。</p>
        </div>
      </div>
    </section>""")

    slides.append(f"""
    <!-- 11: LEARNING CURVES -->
    <section class="slide">
      <div class="kicker">学習状況</div>
      <h2>U-Net は平均 {ep_mean['unet']:.0f} エポックで最良に達し、Point Transformer は平均 {ep_mean['point_transformer']:.0f} エポックまで改善が続いた</h2>
      <div class="img-wrap" style="flex:0 0 auto;margin-top:8px;">{svg_curves}</div>
      <p class="caption" style="margin-top:10px;">Shot を隠す・スキャン方向あり。検証 {n_split['val']} Wafer の RMSE（X・Y 平均、nm）。破線＝同じ隠し方での従来法 {base_val['shot']:.2f} nm、点線＝最良エポック。最良エポックが上限付近（{t['epochs'] - 5} 以上）だった条件は PT {capped_pt} / {len(models) // 2}、U-Net {capped_unet} / {len(models) // 2}。</p>
    </section>""")

    slides.append(f"""
    <!-- 12: WAFER MAP -->
    <section class="slide">
      <div class="kicker">Wafer Map の例</div>
      <h2>同じ Wafer・同じ隠し方で、隠した点の誤差は従来法の {err_rmse(err_best) / err_rmse(err_base):.0%} になった</h2>
      <div class="cols-3" style="gap:18px;">
        {''.join(f'<div class="img-wrap">{m}</div>' for m in maps)}
      </div>
      <p class="caption">テスト Wafer {escape(wafer)}（最良条件での RMSE が中央値の Wafer）、最初の隠し方。誤差は推定 − 実測で、隠した点だけを表示。実測と誤差では矢印の倍率が違う（右下の目盛りを参照）。括弧内は隠した点の RMSE（X・Y 平均）。</p>
    </section>""")

    slides.append(f"""
    <!-- 13: COST -->
    <section class="slide">
      <div class="kicker">計算コスト</div>
      <h2>U-Net は 1 条件 {unet_sec.min():.0f}〜{unet_sec.max():.0f} 秒、① の Point Transformer は約 {pt_mark_min:.0f} 分</h2>
      <div class="body">
        {table(["入力パターン", "モデル", "パラメータ数", "学習時間（秒、平均）", "最良エポック（平均）"], cost_rows, ["left", "left", "right", "right", "right"])}
        <p class="small muted" style="margin:0;">この Mac の CPU、学習 {n_split['train']} Wafer。{len(models)} 条件の学習時間の合計は {total_sec / 60:.0f} 分。パラメータ数は PT 約 18 万、U-Net 約 47 万でそろえていない。</p>
      </div>
    </section>""")

    slides.append(f"""
    <!-- 14: LIMITS -->
    <section class="slide">
      <div class="kicker">限界</div>
      <h2>この結果は模擬データ・1回の学習・テスト {n_split['test']} Wafer での比較</h2>
      <div class="body">
        <div class="cols-2">
          <div class="card"><h3>データ</h3><ul class="small">
            <li>模擬データは自作の式（面内は低次多項式＋外周）。実データの複雑さは入っていない</li>
            <li>スキャン方向が列ごとに交互という配置に、U-Net の結果が依存している可能性</li>
            <li>ノイズ {noise} nm が下限で、最良でも {best_shot.rmse_mean_nm:.2f} nm</li>
          </ul></div>
          <div class="card"><h3>比べ方</h3><ul class="small">
            <li>学習の乱数は 1 通り。順位の入れ替わりは未確認</li>
            <li>PT は {capped_pt} 条件で上限エポック付近まで改善が続いた（学習不足の可能性）</li>
            <li>従来法はスキャン方向の項を持たない。足すと差は縮むはず</li>
            <li>パラメータ数をそろえていない</li>
          </ul></div>
        </div>
      </div>
    </section>""")

    slides.append(f"""
    <!-- 15: CLOSING -->
    <section class="slide">
      <div class="kicker">まとめと次の検証</div>
      <h2>まず ① U-Net を基準にし、実データで PT＋スキャン方向と比べる</h2>
      <div class="body">
        <div class="cols-2">
          <div class="col">
            <h3>今回わかったこと</h3>
            <ul class="list-check small">
              <li>学習した上位条件は従来法より {gap_txt} nm（約 {gap_pct:.0%}）小さい誤差</li>
              <li>② 6 パラ入力は Mark Offset を表せず不利</li>
              <li>PT はスキャン方向チャネルが必須、U-Net は不要</li>
              <li>U-Net は学習が速く、スキャン方向の有無に鈍感</li>
            </ul>
          </div>
          <div class="col">
            <h3>次の検証 <span class="muted small">（未実施）</span></h3>
            <ul class="list-todo small">
              <li>実データ（Excel／ODBC）で同じ比較</li>
              <li>乱数の種を 3〜5 通り変えて順位の安定性を見る</li>
              <li>PT の最大エポックを増やす、パラメータ数をそろえる</li>
              <li>従来法にスキャン方向の項を加えて公平にする</li>
            </ul>
          </div>
        </div>
        <p class="small muted" style="margin:0;">再現：<code class="inline">docs/slides/_src/run_benchmark.py</code> で計算、<code class="inline">build_deck.py</code> でこのスライドを生成。アプリ画面でも同じ条件で実行できる。</p>
      </div>
    </section>""")

    body = "\n".join(slides) + "\n"
    start = template.index("<!-- SLIDES START")
    end = template.index("<!-- SLIDES END -->")
    out = template[:start] + "<!-- SLIDES START -->\n" + body + "    " + template[end:]
    out = out.replace('<html lang="en">', '<html lang="ja">')
    out = re.sub(r"<title>.*?</title>", "<title>Overlay 面内推定の比較：Point Transformer と U-Net（模擬データ）</title>", out)
    out = out.replace("← → or click · Esc overview · N notes", "← → またはクリック · Esc 一覧 · N メモ")
    return out


def main():
    pkl, template_path, out_path = map(Path, sys.argv[1:4])
    result, ds = load(pkl)
    import subprocess
    cite = Path(template_path).parents[1] / "scripts" / "cite.py"
    ref = "src/ovl_ssl/demo_data.py:65-73"
    attrs = subprocess.run([sys.executable, str(cite), ref, "--repo", str(ROOT)], capture_output=True, text=True,
                           check=True).stdout.strip().splitlines()[-1]
    lines = (ROOT / "src/ovl_ssl/demo_data.py").read_text(encoding="utf-8").splitlines()[64:73]
    snippet = escape("\n".join(l[SNIPPET_DEDENT:] if l.startswith(" " * SNIPPET_DEDENT) else l.lstrip() for l in lines), quote=False)
    html = build(result, ds, Path(template_path).read_text(encoding="utf-8"), attrs, snippet)
    Path(out_path).write_text(html, encoding="utf-8")
    print("written", out_path)


if __name__ == "__main__":
    main()
