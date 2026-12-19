"""アンサンブル：複数の手法の推定値を足し合わせる。

- ens_nn       学習する手法（U-Net・MAE・PointMAE など）の単純平均
- ens_weighted ガウス過程回帰と学習する手法の重みつき平均。重みは検証 Wafer で決め、テスト Wafer は使わない
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

SUM_TO_ONE_STRENGTH = 1e3       # 「重みの合計は1」をどれだけ強く守るか（推定値の大きさに対する倍率）


def fit_weights(members: list[np.ndarray], truth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """mask の点で二乗誤差が最小になる重み（どれも 0 以上、合計1）。"""
    if not mask.any():
        return np.full(len(members), 1 / len(members))
    columns = np.stack([m[mask] for m in members], axis=1)
    target = truth[mask]
    strength = SUM_TO_ONE_STRENGTH * max(float(np.linalg.norm(target)), 1.0)
    weights, _ = nnls(np.vstack([columns, np.full(len(members), strength)]), np.append(target, strength))
    return weights / weights.sum()


def combine(members: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    return np.tensordot(weights, np.stack(members), axes=1)
