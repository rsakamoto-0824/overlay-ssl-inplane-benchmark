"""学習データの量と誤差：学習 Wafer を減らして学習し直し、枚数を増やすと誤差が下がるかを見る。

枚数だけの効果を比べるため、テスト・検証の Wafer、隠し方、重みの更新回数はすべての枚数でそろえる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import evaluation

SUBSET_SEED_OFFSET = 30_000


def sizes(counts: list[int], total: int) -> list[int]:
    """全部の学習 Wafer（主な比較で学習済み）より少ない枚数だけを、少ない順に返す。"""
    return sorted({int(n) for n in counts if n < total})


def pick_wafers(total: int, count: int, seed: int) -> np.ndarray:
    """同じ種なら、枚数を増やしても前の Wafer をすべて含む（別の Wafer に入れ替わった影響を混ぜない）。"""
    return np.sort(np.random.default_rng(seed + SUBSET_SEED_OFFSET).permutation(total)[:count])


def trends(curve: pd.DataFrame, per_wafer: pd.DataFrame) -> pd.DataFrame:
    """手法ごとに、最少→最多と、最後の1段階で誤差が下がったか（同じテスト Wafer どうしの検定）。"""
    rows = []
    for key, part in curve.groupby("condition", sort=False):
        part = part.sort_values("train_wafers")
        counts = part["train_wafers"].tolist()
        if len(counts) < 2 or not part["uses_training"].iat[0]:
            continue
        slope = np.polyfit(np.log2(counts), np.log(part["rmse_mean_nm"]), 1)[0]
        steps = {name: _change(per_wafer, key, start, counts[-1]) for name, start in (("total", counts[0]), ("last", counts[-2]))}
        rows.append({"condition": key, "label": part["label"].iat[0], "mask_mode": part["mask_mode"].iat[0],
                     "normalization": part["normalization"].iat[0],
                     "min_wafers": counts[0], "previous_wafers": counts[-2], "max_wafers": counts[-1],
                     "rmse_min_wafers_nm": part["rmse_mean_nm"].iat[0], "rmse_max_wafers_nm": part["rmse_mean_nm"].iat[-1],
                     "per_doubling_pct": float(100 * (np.exp(slope) - 1)),
                     **{f"{name}_{k}": v for name, step in steps.items() for k, v in step.items()}})
    return pd.DataFrame(rows)


def _change(per_wafer: pd.DataFrame, key: str, start: int, end: int) -> dict:
    rows = per_wafer[(per_wafer["condition"] == key) & per_wafer["train_wafers"].isin([start, end])]
    renamed = rows.assign(condition=np.where(rows["train_wafers"] == end, "end", "start"))
    out = evaluation.compare_with_benchmark(renamed, "end", "start")
    verdict = {"基準より良い": "改善", "基準より悪い": "悪化"}.get(out["verdict"], out["verdict"])
    return {"change_pct": -out["improvement_pct"], "p_value": out["p_value"], "verdict": verdict}
