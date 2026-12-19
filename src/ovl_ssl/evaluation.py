"""結果の集計：誤差の指標、基準との比較、半径ごとの誤差、学習の収束の判定。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .preprocess import WaferDataset

RADIUS_EDGES_MM = (0.0, 50.0, 100.0, 125.0, 150.0)
BOOTSTRAP_SAMPLES = 2000
CONFIDENCE = 0.95
SIGNIFICANCE = 0.05
MIN_WAFERS_FOR_TEST = 6         # これより少ないと Wilcoxon 検定で有意になり得ない

# ---- 収束の判定 ----
CONVERGENCE_WINDOW_RATIO = 0.15     # 最後の15%のエポックでの改善を見る
CONVERGENCE_WINDOW_MIN = 10
CONVERGENCE_IMPROVEMENT = 0.01      # この期間の改善が1%未満なら「ほぼ収束」
OVERFIT_VAL_INCREASE = 0.10         # 検証損失が最小値より10%以上悪化したら「過学習の兆候」


def point_frame(key: str, seed: int, repeat: int, part: WaferDataset, pred: np.ndarray, hidden: np.ndarray) -> pd.DataFrame:
    """隠した点の真値と推定値の表（X・Y を縦に並べる）。"""
    frames = []
    for axis, name in enumerate("XY"):
        w, s, m = np.nonzero(hidden[..., axis])
        frames.append(pd.DataFrame({
            "condition": key, "seed": seed, "repeat": repeat, "Wafer": part.wafers["Wafer"].to_numpy()[w],
            "shotNo": part.shot_no[s], "markIndex": m + 1, "axis": name,
            "x_mm": part.mark_xy[s, m, 0], "y_mm": part.mark_xy[s, m, 1],
            "true_nm": part.values[w, s, m, axis], "pred_nm": pred[w, s, m, axis],
        }))
    out = pd.concat(frames, ignore_index=True)
    out["error_nm"] = out["pred_nm"] - out["true_nm"]
    return out


def rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(error)))) if len(error) else float("nan")


def error_metrics(points: pd.DataFrame) -> dict:
    metrics = {}
    for name in "XY":
        p = points[points["axis"] == name]
        err = p["error_nm"].to_numpy()
        key = name.lower()
        sst = float(((p["true_nm"] - p["true_nm"].mean()) ** 2).sum())
        metrics[f"rmse_{key}_nm"] = rmse(err)
        metrics[f"mae_{key}_nm"] = float(np.mean(np.abs(err)))
        metrics[f"r2_{key}"] = float(1 - (err ** 2).sum() / sst) if sst > 0 else float("nan")
        metrics[f"n_{key}"] = int(len(err))
    metrics["rmse_mean_nm"] = (metrics["rmse_x_nm"] + metrics["rmse_y_nm"]) / 2
    by_seed = [mean_axis_rmse(p) for _, p in points.groupby("seed")]
    metrics["rmse_seed_sd_nm"] = float(np.std(by_seed, ddof=1)) if len(by_seed) > 1 else float("nan")
    return metrics


def mean_axis_rmse(points: pd.DataFrame) -> float:
    return float(np.mean([rmse(p["error_nm"].to_numpy()) for _, p in points.groupby("axis")]))


def wafer_rmse(key: str, points: pd.DataFrame) -> pd.DataFrame:
    per = (points.assign(sq=points["error_nm"] ** 2).groupby(["Wafer", "axis"], sort=False)["sq"].mean() ** 0.5).unstack("axis")
    return pd.DataFrame({"condition": key, "Wafer": per.index, "rmse_x_nm": per.get("X", np.nan).to_numpy(),
                         "rmse_y_nm": per.get("Y", np.nan).to_numpy()})


def radius_rmse(key: str, points: pd.DataFrame) -> list[dict]:
    radius = np.hypot(points["x_mm"], points["y_mm"])
    rows = []
    for low, high in zip(RADIUS_EDGES_MM[:-1], RADIUS_EDGES_MM[1:]):
        inside = points[(radius >= low) & (radius < high)]
        if len(inside):
            rows.append({"condition": key, "zone": f"{low:.0f}〜{high:.0f} mm", "rmse_mean_nm": mean_axis_rmse(inside),
                         "n": len(inside)})
    return rows


def compare_with_benchmark(per_wafer: pd.DataFrame, key: str, benchmark: str, seed: int = 0) -> dict:
    """同じテスト Wafer・同じ隠し方での、基準との差（Wafer を単位とした対応のある比較）。"""
    table = {}
    for name in (key, benchmark):
        p = per_wafer[per_wafer["condition"] == name].set_index("Wafer")
        table[name] = p[["rmse_x_nm", "rmse_y_nm"]].mean(axis=1)
    diff = (table[key] - table[benchmark]).dropna().to_numpy()
    if key == benchmark or len(diff) == 0:
        return {"improvement_pct": 0.0 if key == benchmark else float("nan"), "wafers_better": None,
                "wafers_total": len(diff), "diff_low_nm": None, "diff_high_nm": None, "p_value": None,
                "verdict": "基準" if key == benchmark else "比較できません"}
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), (BOOTSTRAP_SAMPLES, len(diff)))].mean(axis=1)
    tail = (1 - CONFIDENCE) / 2
    p_value = float(wilcoxon(diff).pvalue) if len(diff) >= MIN_WAFERS_FOR_TEST and np.any(diff != 0) else None
    if p_value is None:
        verdict = "Wafer が少なく判定できません"
    elif p_value >= SIGNIFICANCE:
        verdict = "差は明確でない"
    else:
        verdict = "基準より良い" if np.median(diff) < 0 else "基準より悪い"
    return {"improvement_pct": float(-100 * diff.mean() / table[benchmark].mean()),
            "wafers_better": int((diff < 0).sum()), "wafers_total": len(diff),
            "diff_low_nm": float(np.quantile(boot, tail)), "diff_high_nm": float(np.quantile(boot, 1 - tail)),
            "p_value": p_value, "verdict": verdict}


def convergence(history: list[dict], patience: int) -> dict:
    """回帰の学習履歴から、収束したか・過学習の兆候があるかを判定する。"""
    rows = [h for h in history if h["stage"] == "regression"]
    if not rows:
        return {"status": "未学習", "detail": "学習の記録がありません。"}
    score = np.array([(h["val_rmse_x_nm"] + h["val_rmse_y_nm"]) / 2 for h in rows])
    val_loss = np.array([h["val_loss"] for h in rows])
    best = int(np.argmin(score))
    best_epoch = rows[-1].get("best_epoch", rows[best]["stage_epoch"])      # 0 は「始める前の重みが最良」
    last = rows[-1]["stage_epoch"]
    stopped_early = last - best_epoch >= patience and last < rows[-1]["stage_epochs"]
    window = max(CONVERGENCE_WINDOW_MIN, int(round(len(score) * CONVERGENCE_WINDOW_RATIO)))
    notes = []
    if len(score) <= window:
        status = "未収束"
        notes.append(f"エポック数が {len(score)} と少なく、収束を判定できません。最大エポックを増やしてください。")
    else:
        before = score[:-window].min()
        gain = max(0.0, (before - score.min()) / before)
        if stopped_early:
            status = "収束"
            notes.append(f"検証RMSEが {patience} エポック改善せず、早期終了しました。")
        elif gain < CONVERGENCE_IMPROVEMENT:
            # 学習率を下げ切ると、学習が足りなくても頭打ちに見えるため、「収束」とは分ける
            status = "ほぼ収束"
            notes.append(f"最大エポックまで学習し、最後の {window} エポックの改善は {100 * gain:.1f}% です。"
                         "最大エポックを増やしても変わらなければ収束しています。")
        else:
            status = "未収束"
            notes.append(f"最後の {window} エポックでも {100 * gain:.1f}% 改善しています。最大エポックを増やしてください。")
    if val_loss[-1] > (1 + OVERFIT_VAL_INCREASE) * val_loss.min() and rows[-1]["train_loss"] < rows[best]["train_loss"]:
        notes.append("検証損失が最小値から上がっており、過学習の兆候があります（評価には最良エポックの重みを使います）。")
    if best_epoch == 0:
        notes.append("回帰の学習では改善しなかったため、事前学習の重みを使っています。"
                     "早期終了したときは、早期終了のエポック数を増やすか、回帰の学習率を下げてください。")
    return {"status": status, "detail": " ".join(notes), "best_epoch": best_epoch}


def gpr_convergence(records: list[dict]) -> dict:
    """ガウス過程回帰の超パラメータ最適化がうまくいったかのまとめ。"""
    if not records:
        return {"status": "未収束", "detail": "当てはめた Wafer がありません。"}
    frame = pd.DataFrame(records)
    ok, bound = float(frame["converged"].mean()), float(frame["at_bound"].mean())
    return {"status": "収束" if ok >= 0.95 else "一部未収束",
            "detail": f"最適化の収束 {100 * ok:.1f}%、超パラメータが探索範囲の端 {100 * bound:.1f}%（{len(frame)} 回の当てはめ）。"}
