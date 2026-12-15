"""参考の従来法：LUCAS の加法カーネルによるガウス過程回帰（GPR）。

LUCAS（社内のアライメント推定アプリ、src/models/gpr.py・+alignest/recommendedMethods.m）の
既定の設定に合わせる。
- 説明変数：Wafer 上の X・Y・半径を Wafer 半径（150 mm）で割った値（LUCAS の「X,Y,半径」）
- カーネル：k = k_空間 + τ_scan²·[Scan方向が同じ] + τ_mark²·[Mark番号が同じ]
  k_空間 は等方の Matérn 5/2（σf² (1 + √5 r + 5r²/3) exp(−√5 r)、r は長さスケールで割った距離）
- 平均：定数。係数は一般化最小二乗で求め、尤度から消去する（プロファイル尤度）
- 超パラメータ（ℓ・σf・τ_scan・τ_mark・σn）：見えている点の対数周辺尤度の最大化（L-BFGS-B）
- Wafer ごと・X と Y を別々に当てはめる
質的変数の効果を平均0・分散 τ² の確率変数（変量効果）とみなすので、点が少ない水準は効果を0へ縮める。
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.optimize import minimize

from .config import WAFER_RADIUS_LIMIT_MM

LOG_2PI = np.log(2.0 * np.pi)
SQRT5 = np.sqrt(5.0)
# 探索範囲と初期値は LUCAS と同じ（σ・τ は見えている点の標準偏差に対する倍率）
LENGTH_SCALE_BOUNDS = (1e-3, 1e3)
SIGNAL_STD_BOUNDS = (1e-3, 1e3)
NOISE_STD_BOUNDS = (1e-2, 1e1)
CATEGORICAL_STD_BOUNDS = (1e-4, 1e1)
CATEGORICAL_STD_START = 0.2
MAX_ITERATIONS = 300
JITTER = 1e-10
FAILED_OBJECTIVE = 1e20
MIN_POINTS = 5  # これ未満の点しか見えていない Wafer・軸は、見えている点の平均で埋める


def explanatory_features(x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """LUCAS の説明変数「X,Y,半径」（Wafer 半径で割った無次元量）。"""
    x = np.asarray(x_mm, dtype=float) / WAFER_RADIUS_LIMIT_MM
    y = np.asarray(y_mm, dtype=float) / WAFER_RADIUS_LIMIT_MM
    return np.column_stack([x, y, np.hypot(x, y)])


def _squared_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)


def _same_level(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.asarray(a)[:, None] == np.asarray(b)[None, :]).astype(float)


def _matern52(r2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """g(r²) と dg/d(r²)。"""
    r = np.sqrt(np.maximum(r2, 0.0))
    e = np.exp(-SQRT5 * r)
    return (1.0 + SQRT5 * r + (5.0 / 3.0) * r2) * e, -(5.0 / 6.0) * (1.0 + SQRT5 * r) * e


class AdditiveGP:
    """1つの Wafer・1つの軸の GPR。パラメータの並び：[log ℓ, log σf, log τ_scan, log τ_mark, log σn]。"""

    def __init__(self, feats: np.ndarray, scan: np.ndarray, mark: np.ndarray):
        self.sq = _squared_distance(feats, feats)
        self.same = (_same_level(scan, scan), _same_level(mark, mark))
        self.n = feats.shape[0]
        # 長さスケールの初期値：説明変数ごとの標準偏差の平均（LUCAS・fitrgp と同じ考え方）
        self.length_start = float(np.mean(np.maximum(np.std(feats, axis=0), 1e-3)))

    def _kernel(self, p: np.ndarray):
        length, signal_var = np.exp(p[0]), np.exp(2.0 * p[1])
        tau_var = np.exp(2.0 * p[2:4])
        r2 = self.sq / length**2
        g, h = _matern52(r2)
        kernel = signal_var * g
        grads = [signal_var * h * (-2.0 * r2), 2.0 * kernel]
        for var, same in zip(tau_var, self.same):
            kernel = kernel + var * same
            grads.append(2.0 * var * same)
        return kernel, grads, float(np.exp(2.0 * p[4]))

    def objective(self, p: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        """負の対数周辺尤度（定数の平均を消去したプロファイル尤度）とその勾配。"""
        kernel, grads, noise_var = self._kernel(p)
        ky = kernel + noise_var * np.eye(self.n)
        try:
            factor = cho_factor(ky, lower=True, check_finite=False)
        except LinAlgError:
            return FAILED_OBJECTIVE, np.zeros_like(p)
        ky_inv = cho_solve(factor, np.eye(self.n), check_finite=False)
        kinv_h = ky_inv.sum(axis=1)
        kinv_y = ky_inv @ y
        beta = float(kinv_h @ y) / float(kinv_h.sum())
        a = kinv_y - kinv_h * beta
        log_det = 2.0 * np.sum(np.log(np.diag(factor[0])))
        value = 0.5 * float((y - beta) @ a) + 0.5 * log_det + 0.5 * self.n * LOG_2PI
        weight = ky_inv - np.outer(a, a)
        gradient = np.array([0.5 * np.sum(weight * g) for g in grads] + [noise_var * np.trace(weight)])
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            return FAILED_OBJECTIVE, np.zeros_like(p)
        return value, gradient

    def fit(self, y: np.ndarray) -> np.ndarray:
        std_y = max(float(np.std(y)), 1e-6)
        bounds = [tuple(np.log(LENGTH_SCALE_BOUNDS)),
                  tuple(np.log(np.array(SIGNAL_STD_BOUNDS) * std_y)),
                  *[tuple(np.log(np.array(CATEGORICAL_STD_BOUNDS) * std_y))] * 2,
                  tuple(np.log(np.array(NOISE_STD_BOUNDS) * std_y))]
        start = np.array([np.log(self.length_start), np.log(std_y / np.sqrt(2.0)),
                          np.log(CATEGORICAL_STD_START * std_y), np.log(CATEGORICAL_STD_START * std_y),
                          np.log(std_y / np.sqrt(2.0))])
        start = np.clip(start, [b[0] for b in bounds], [b[1] for b in bounds])
        result = minimize(self.objective, start, args=(y,), jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": MAX_ITERATIONS})
        ok = np.isfinite(result.fun) and result.fun < FAILED_OBJECTIVE
        return result.x if ok else start

    def predict(self, p: np.ndarray, y: np.ndarray, cross_sq: np.ndarray, cross_same: tuple) -> np.ndarray:
        kernel, _, noise_var = self._kernel(p)
        ky = kernel + noise_var * np.eye(self.n)
        ky += JITTER * np.trace(ky) / self.n * np.eye(self.n)
        factor = cho_factor(ky, lower=True, check_finite=False)
        kinv_h = cho_solve(factor, np.ones(self.n), check_finite=False)
        beta = float(kinv_h @ y) / float(kinv_h.sum())
        a = cho_solve(factor, y - beta, check_finite=False)
        cross = np.exp(2.0 * p[1]) * _matern52(cross_sq / np.exp(2.0 * p[0]))[0]
        for log_tau, same in zip(p[2:4], cross_same):
            cross = cross + np.exp(2.0 * log_tau) * same
        return beta + cross @ a


def predict_wafers(values: np.ndarray, hidden: np.ndarray, mark_xy: np.ndarray,
                   direction: np.ndarray) -> np.ndarray:
    """見えている点で GPR を当てはめ、全点の推定値を返す。

    values [W,S,M,2]（NaN＝無効）、hidden [W,S,M,2]（True＝隠した点）、mark_xy [S,M,2] mm、direction [W,S] ±1。
    """
    n_w, n_s, n_m, _ = values.shape
    feats = explanatory_features(mark_xy[..., 0].reshape(-1), mark_xy[..., 1].reshape(-1))
    mark = np.tile(np.arange(n_m), n_s)
    sq_all = _squared_distance(feats, feats)
    out = np.zeros_like(values)
    for w in range(n_w):
        scan = np.repeat(direction[w], n_m)
        same_all = (_same_level(scan, scan), _same_level(mark, mark))
        for axis in range(2):
            v = values[w, :, :, axis].reshape(-1)
            use = ~np.isnan(v) & ~hidden[w, :, :, axis].reshape(-1)
            if use.sum() < MIN_POINTS:
                out[w, :, :, axis] = np.nanmean(v[use]) if use.any() else 0.0
                continue
            gp = AdditiveGP(feats[use], scan[use], mark[use])
            params = gp.fit(v[use])
            pred = gp.predict(params, v[use], sq_all[:, use], tuple(s[:, use] for s in same_all))
            out[w, :, :, axis] = pred.reshape(n_s, n_m)
    return out
