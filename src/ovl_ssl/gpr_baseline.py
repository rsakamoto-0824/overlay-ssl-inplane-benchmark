"""基準（ベンチマーク）のガウス過程回帰（GPR）：加法カーネルで質的変数と交互作用を扱う。

LUCAS（アライメント推定アプリ）の「加法カーネル＋交互作用」（additive_int）と同じ式。
- 説明変数：Wafer 上の X・Y・半径を Wafer 半径（150 mm）で割った値
- カーネル：k = k_空間 + τ_scan²·δ_scan + τ_mark²·δ_mark + τ_scan×mark²·δ_scan·δ_mark
  δ は水準が同じなら 1。k_空間 は等方の Matérn 5/2（既定）
- 平均：定数。係数は一般化最小二乗で求め、尤度から消去する（プロファイル尤度）
- 超パラメータ：見えている点の対数周辺尤度の最大化（L-BFGS-B）
- Wafer ごと・X と Y を別々に当てはめる
質的変数の効果を平均0・分散 τ² の確率変数（変量効果）とみなすので、効果が無ければ τ が小さくなり、自動で効かなくなる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.optimize import minimize

from .config import WAFER_RADIUS_LIMIT_MM, GprSettings

LOG_2PI = np.log(2.0 * np.pi)
SQRT3, SQRT5 = np.sqrt(3.0), np.sqrt(5.0)
# 探索範囲と初期値は LUCAS と同じ（σ・τ は見えている点の標準偏差に対する倍率）
LENGTH_SCALE_BOUNDS = (1e-3, 1e3)
SIGNAL_STD_BOUNDS = (1e-3, 1e3)
NOISE_STD_UPPER = 1e1
CATEGORICAL_STD_BOUNDS = (1e-4, 1e1)
CATEGORICAL_STD_START = 0.2
MAX_ITERATIONS = 300
RESTART_LOG_SD = 1.0        # やり直しの初期値を対数目盛でずらす大きさ
BOUND_TOLERANCE = 1e-3      # 対数目盛でこれより近ければ「探索範囲の端」とみなす
JITTER = 1e-10
FAILED_OBJECTIVE = 1e20
MIN_POINTS = 5  # これ未満の点しか見えていない Wafer・軸は、見えている点の平均で埋める
TERM_NAMES = ("scan", "mark", "scan_mark")


def explanatory_features(x_mm: np.ndarray, y_mm: np.ndarray, use_radius: bool = True) -> np.ndarray:
    """説明変数（Wafer 半径で割った無次元量）。"""
    x = np.asarray(x_mm, dtype=float) / WAFER_RADIUS_LIMIT_MM
    y = np.asarray(y_mm, dtype=float) / WAFER_RADIUS_LIMIT_MM
    return np.column_stack([x, y, np.hypot(x, y)] if use_radius else [x, y])


def _squared_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)


def _same_level(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.asarray(a)[:, None] == np.asarray(b)[None, :]).astype(float)


def spatial_kernel(name: str, r2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """g(r²) と dg/d(r²)。r は長さスケールで割った距離。"""
    r = np.sqrt(np.maximum(r2, 0.0))
    if name == "matern52":
        e = np.exp(-SQRT5 * r)
        return (1.0 + SQRT5 * r + (5.0 / 3.0) * r2) * e, -(5.0 / 6.0) * (1.0 + SQRT5 * r) * e
    if name == "matern32":
        e = np.exp(-SQRT3 * r)
        return (1.0 + SQRT3 * r) * e, -1.5 * e
    if name == "rbf":
        g = np.exp(-0.5 * r2)
        return g, -0.5 * g
    raise ValueError(f"不明なカーネル: {name}")


def categorical_terms(scan_a, mark_a, scan_b, mark_b, interaction: bool) -> tuple[np.ndarray, ...]:
    """加法カーネルの質的変数の項（同じ水準なら1の行列）。交互作用は2つの積。"""
    scan, mark = _same_level(scan_a, scan_b), _same_level(mark_a, mark_b)
    return (scan, mark, scan * mark) if interaction else (scan, mark)


@dataclass
class FitResult:
    params: np.ndarray
    converged: bool
    at_bound: bool      # 長さ・信号・ノイズのどれかが探索範囲の端にある


class AdditiveGP:
    """1つの Wafer・1つの軸の GPR。パラメータの並び：[log ℓ, log σf, log τ_1 … log τ_K, log σn]。"""

    def __init__(self, feats: np.ndarray, terms: tuple[np.ndarray, ...], settings: GprSettings | None = None):
        self.settings = settings or GprSettings()
        self.sq = _squared_distance(feats, feats)
        self.terms = terms
        self.n_terms = len(terms)
        self.n = feats.shape[0]
        # 長さスケールの初期値：説明変数ごとの標準偏差の平均（LUCAS・fitrgp と同じ考え方）
        self.length_start = float(np.mean(np.maximum(np.std(feats, axis=0), 1e-3)))

    def _kernel(self, p: np.ndarray):
        signal_var = np.exp(2.0 * p[1])
        r2 = self.sq / np.exp(2.0 * p[0])
        g, h = spatial_kernel(self.settings.kernel, r2)
        kernel = signal_var * g
        grads = [signal_var * h * (-2.0 * r2), 2.0 * kernel]
        for log_tau, same in zip(p[2:2 + self.n_terms], self.terms):
            part = np.exp(2.0 * log_tau) * same
            kernel = kernel + part
            grads.append(2.0 * part)
        return kernel, grads, float(np.exp(2.0 * p[-1]))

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

    def fit(self, y: np.ndarray, seed: int = 0) -> FitResult:
        std_y = max(float(np.std(y)), 1e-6)
        tau_bound = tuple(np.log(np.array(CATEGORICAL_STD_BOUNDS) * std_y))
        bounds = [tuple(np.log(LENGTH_SCALE_BOUNDS)),
                  tuple(np.log(np.array(SIGNAL_STD_BOUNDS) * std_y)),
                  *[tau_bound] * self.n_terms,
                  tuple(np.log(np.array([self.settings.noise_floor_ratio, NOISE_STD_UPPER]) * std_y))]
        low, high = np.array(bounds).T
        start = np.array([np.log(self.length_start), np.log(std_y / np.sqrt(2.0)),
                          *[np.log(CATEGORICAL_STD_START * std_y)] * self.n_terms,
                          np.log(std_y / np.sqrt(2.0))])
        rng = np.random.default_rng(seed)
        starts = [start] + [start + rng.normal(0, RESTART_LOG_SD, len(start)) for _ in range(self.settings.restarts)]
        best = None
        for s in starts:
            result = minimize(self.objective, np.clip(s, low, high), args=(y,), jac=True, method="L-BFGS-B",
                              bounds=bounds, options={"maxiter": MAX_ITERATIONS})
            if np.isfinite(result.fun) and result.fun < FAILED_OBJECTIVE and (best is None or result.fun < best.fun):
                best = result
        if best is None:
            return FitResult(np.clip(start, low, high), False, False)
        spatial = [0, 1, len(start) - 1]      # τ が下限に近いのは「効果なし」の意味で、異常ではない
        near = (np.abs(best.x - low) < BOUND_TOLERANCE) | (np.abs(best.x - high) < BOUND_TOLERANCE)
        return FitResult(best.x, bool(best.success), bool(near[spatial].any()))

    def predict(self, p: np.ndarray, y: np.ndarray, cross_sq: np.ndarray, cross_terms: tuple) -> np.ndarray:
        kernel, _, noise_var = self._kernel(p)
        ky = kernel + noise_var * np.eye(self.n)
        ky += JITTER * np.trace(ky) / self.n * np.eye(self.n)
        factor = cho_factor(ky, lower=True, check_finite=False)
        kinv_h = cho_solve(factor, np.ones(self.n), check_finite=False)
        beta = float(kinv_h @ y) / float(kinv_h.sum())
        a = cho_solve(factor, y - beta, check_finite=False)
        cross = np.exp(2.0 * p[1]) * spatial_kernel(self.settings.kernel, cross_sq / np.exp(2.0 * p[0]))[0]
        for log_tau, same in zip(p[2:2 + self.n_terms], cross_terms):
            cross = cross + np.exp(2.0 * log_tau) * same
        return beta + cross @ a


def predict_wafers(values: np.ndarray, hidden: np.ndarray, mark_xy: np.ndarray, direction: np.ndarray,
                   settings: GprSettings | None = None, interaction: bool = True, on_wafer=None,
                   ) -> tuple[np.ndarray, list[dict]]:
    """見えている点で GPR を当てはめ、全点の推定値と、当てはめの記録（超パラメータ・収束）を返す。

    values [W,S,M,2]（NaN＝無効）、hidden [W,S,M,2]（True＝隠した点）、mark_xy [S,M,2] mm、direction [W,S] ±1。
    """
    settings = settings or GprSettings()
    n_w, n_s, n_m, _ = values.shape
    feats = explanatory_features(mark_xy[..., 0].reshape(-1), mark_xy[..., 1].reshape(-1), settings.use_radius)
    mark = np.tile(np.arange(n_m), n_s)
    sq_all = _squared_distance(feats, feats)
    out = np.zeros_like(values)
    records = []
    for w in range(n_w):
        scan = np.repeat(direction[w], n_m)
        terms_all = categorical_terms(scan, mark, scan, mark, interaction)
        for axis in range(2):
            v = values[w, :, :, axis].reshape(-1)
            use = ~np.isnan(v) & ~hidden[w, :, :, axis].reshape(-1)
            if use.sum() < MIN_POINTS:
                out[w, :, :, axis] = np.nanmean(v[use]) if use.any() else 0.0
                continue
            gp = AdditiveGP(feats[use], tuple(t[np.ix_(use, use)] for t in terms_all), settings)
            fit = gp.fit(v[use])
            pred = gp.predict(fit.params, v[use], sq_all[:, use], tuple(t[:, use] for t in terms_all))
            out[w, :, :, axis] = pred.reshape(n_s, n_m)
            records.append(_record(w, "XY"[axis], fit, int(use.sum())))
        if on_wafer is not None:
            on_wafer()
    return out, records


def _record(wafer_index: int, axis: str, fit: FitResult, n_points: int) -> dict:
    p = np.exp(fit.params)
    record = {"wafer_index": wafer_index, "axis": axis, "n_points": n_points, "converged": fit.converged,
              "at_bound": fit.at_bound, "length_mm": float(p[0] * WAFER_RADIUS_LIMIT_MM), "signal_nm": float(p[1])}
    for name, tau in zip(TERM_NAMES, p[2:-1]):
        record[f"tau_{name}_nm"] = float(tau)
    record["noise_nm"] = float(p[-1])
    return record


def training_mean(values: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """学習 Wafer の平均の面内傾向 [S,M,2]。一度も計測されていない位置は全体の平均で埋める。"""
    with np.errstate(invalid="ignore"):
        count = (~np.isnan(values)).sum(axis=0)
        total = np.nansum(values, axis=0)
    overall = np.nanmean(values.reshape(-1, 2), axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), overall)
