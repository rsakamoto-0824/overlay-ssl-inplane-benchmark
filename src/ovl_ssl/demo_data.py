"""動作確認・比較検証用の模擬データ（実データ・社内データは使わない）。

- generate()            : 単純な条件。低次多項式＋外周の巻き上がり＋ Mark・Scan の一定のずれ
- generate_production() : 量産を想定した条件。多数のモードが混ざり、Scan×Mark の交互作用を持つ
どちらも未計測（Sts=-1）、外れ値、重複行を少し混ぜる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SHOT_PITCH_MM = (26.0, 33.0)
MARK_UV_MM = [(-12.0, 15.0), (12.0, 15.0), (-12.0, -15.0), (12.0, -15.0)]
WAFER_EDGE_MM = 147.0
NOISE_NM = 0.8
OUTLIER_RATE = 0.003
OUTLIER_SIZE_NM = 25.0
MISSING_RATE = 0.005
DUPLICATE_RATE = 0.002
WAFERS_PER_LOT = 10
BASE_TIME = pd.Timestamp("2026-01-05 08:00:00")


def shot_layout() -> tuple[np.ndarray, np.ndarray]:
    px, py = SHOT_PITCH_MM
    centers, cols = [], []
    for i in range(-6, 7):
        for j in range(-5, 6):
            cx, cy = i * px, j * py
            corners = [(cx + u, cy + v) for u, v in MARK_UV_MM]
            if any(np.hypot(x, y) < WAFER_EDGE_MM for x, y in corners) and np.hypot(cx, cy) < 150:
                centers.append((cx, cy))
                cols.append(i)
    return np.array(centers), np.array(cols)


def generate(n_wafers: int = 60, seed: int = 0) -> pd.DataFrame:
    if n_wafers < 3:
        raise ValueError("模擬データの Wafer 数は3以上にしてください。")
    rng = np.random.default_rng(seed)
    centers, cols = shot_layout()
    mark_uv = np.array(MARK_UV_MM)
    direction = np.where(cols % 2 == 0, 1, 2)
    rows = []
    n_lots = int(np.ceil(n_wafers / WAFERS_PER_LOT))
    for lot in range(n_lots):
        lot_name = f"DEMO{lot + 1:02d}"
        lot_coef = rng.normal(0, 3, size=(2, 6))
        lot_intra = rng.normal(0, 0.15, size=4)           # Mx, My, Rx, Ry (nm/mm)
        mark_offset = rng.normal(0, 1.5, size=(4, 2))
        scan_offset = rng.normal(0, 1.5, size=2)
        for k in range(WAFERS_PER_LOT):
            w = lot * WAFERS_PER_LOT + k
            if w >= n_wafers:
                break
            wafer_id = f"{lot_name}-{k + 1:02d}"
            when = BASE_TIME + pd.Timedelta(hours=6 * w)
            coef = lot_coef + rng.normal(0, 1.0, size=(2, 6))
            intra = lot_intra + rng.normal(0, 0.05, size=4)
            edge = rng.normal(0, 4.0, size=2)
            for s, ((cx, cy), d) in enumerate(zip(centers, direction)):
                for m, (u, v) in enumerate(mark_uv):
                    x, y = (cx + u) / 150, (cy + v) / 150
                    r = np.hypot(x, y)
                    basis = np.array([1, x, y, x * y, x * x - y * y, r ** 4])
                    rolloff = np.exp((r - 1) / 0.08)
                    sign = 1 if d == 1 else -1
                    dx = basis @ coef[0] + edge[0] * rolloff * x / max(r, 1e-6) \
                        + intra[0] * u - intra[2] * v + mark_offset[m, 0] + sign * scan_offset[0]
                    dy = basis @ coef[1] + edge[1] * rolloff * y / max(r, 1e-6) \
                        + intra[1] * v + intra[3] * u + mark_offset[m, 1] + sign * scan_offset[1]
                    dx += rng.normal(0, NOISE_NM)
                    dy += rng.normal(0, NOISE_NM)
                    if rng.random() < OUTLIER_RATE:
                        dx += rng.choice([-1, 1]) * OUTLIER_SIZE_NM
                    sts_x = -1 if rng.random() < MISSING_RATE else 0
                    sts_y = -1 if rng.random() < MISSING_RATE else 0
                    row = {
                        "Wafer": wafer_id, "DateTime": when, "shotNo": s + 1, "Direction": int(d),
                        "Xmm": cx, "Ymm": cy, "Radius": float(np.hypot(cx, cy)), "markNo": m + 1,
                        "markXmm": u, "markYmm": v,
                        "measX": round(dx, 3) if sts_x == 0 else 0.0,
                        "measY": round(dy, 3) if sts_y == 0 else 0.0,
                        "StsX": sts_x, "StsY": sts_y,
                    }
                    rows.append(row)
                    if rng.random() < DUPLICATE_RATE:
                        dup = dict(row)
                        dup["measX"] = round(row["measX"] + rng.normal(0, NOISE_NM), 3)
                        rows.append(dup)
    return pd.DataFrame(rows)


# ---------- 量産を想定した条件 ----------
N_FINGERPRINTS = 12              # 装置・チャンバー・工程に由来する、Wafer 間で共通の面内傾向の数
N_CHAMBERS = 3
WAFERS_PER_PRODUCTION_LOT = 25
MAX_POLY_ORDER = 6
FIELD_STD_NM = 3.0               # 面内傾向の大きさ（標準偏差）。共通＋Wafer 固有の合計
SHOT_NOISE_NM = 0.3
MARK_NOISE_NM = 0.5
SCAN_STD_NM = 1.0
MARK_STD_NM = 0.8
INTERACTION_STD_NM = 0.8         # Scan×Mark の組み合わせのずれ
QUALITATIVE_JITTER = 0.2         # 上の3つの Wafer ごとのばらつき（大きさに対する比）
INTRA_STD_NM_PER_MM = 0.06       # Shot 倍率・回転


def noise_std_nm() -> float:
    """量産想定データのノイズ（どの手法でもこれより小さい RMSE にはならない目安）。"""
    return float(np.hypot(SHOT_NOISE_NM, MARK_NOISE_NM))


def _polynomial_basis(x: np.ndarray, y: np.ndarray, order: int) -> np.ndarray:
    return np.stack([x ** (n - k) * y ** k for n in range(order + 1) for k in range(n + 1)], axis=-1)


def _orthonormal(basis: np.ndarray) -> np.ndarray:
    """計測点の上で直交化し、各列の二乗平均を1にする（次数ごとの大きさをそろえるため）。"""
    q, _ = np.linalg.qr(basis)
    return q * np.sqrt(len(basis))


def _fingerprints(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """共通の面内傾向 [点, 軸, モード]：高次のうねり・外周・局所的な盛り上がり・同心円状の波を混ぜる。"""
    smooth = _orthonormal(_polynomial_basis(x, y, MAX_POLY_ORDER))
    r, theta = np.hypot(x, y), np.arctan2(y, x)
    modes = []
    for k in range(N_FINGERPRINTS):
        fields = []
        for _ in range(2):
            kind = k % 4
            if kind == 0:
                field = smooth @ rng.normal(0, 1, smooth.shape[1])
            elif kind == 1:
                field = np.exp((r - 1) / rng.uniform(0.05, 0.12)) * np.cos(rng.integers(0, 4) * theta + rng.uniform(0, 6.28))
            elif kind == 2:
                cx, cy, width = *rng.uniform(-0.7, 0.7, 2), rng.uniform(0.15, 0.35)
                field = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * width ** 2))
            else:
                field = np.cos(rng.uniform(5, 10) * r + rng.integers(0, 3) * theta + rng.uniform(0, 6.28))
            field = field - field.mean()
            fields.append(field / field.std())
        modes.append(np.stack(fields, axis=1))
    return np.stack(modes, axis=-1)


def generate_production(n_wafers: int = 150, seed: int = 0, shared_ratio: float = 0.5) -> pd.DataFrame:
    """量産を想定した模擬データ。

    shared_ratio は、面内傾向の分散のうち「Wafer 間で共通の傾向の組み合わせ」で決まる割合（0〜1）。
    残りは Wafer 固有のなめらかな傾向。学習で得をするのは共通の部分だけなので、結果はこの値で大きく変わる。
    実際のラインでの値は分からないため、複数の値で比べること。
    """
    if n_wafers < 3:
        raise ValueError("模擬データの Wafer 数は3以上にしてください。")
    if not 0 <= shared_ratio <= 1:
        raise ValueError("共通の面内傾向の割合は0〜1にしてください。")
    rng = np.random.default_rng(seed)
    centers, cols = shot_layout()
    uv = np.array(MARK_UV_MM)
    n_s, n_m = len(centers), len(uv)
    rows_index = np.round(centers[:, 1] / SHOT_PITCH_MM[1]).astype(int)
    direction = np.where((cols + rows_index) % 2 == 0, 1, 2)
    sign = np.where(direction == 1, 1.0, -1.0)
    xy = ((centers[:, None] + uv[None]) / 150).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    shared_modes = _fingerprints(x, y, rng)                               # [P,2,K]
    smooth = _orthonormal(_polynomial_basis(x, y, MAX_POLY_ORDER))
    orders = np.array([n for n in range(MAX_POLY_ORDER + 1) for _ in range(n + 1)])
    own_weight = 0.75 ** orders                                           # 高次ほど小さい
    own_weight = own_weight / np.sqrt((own_weight ** 2).sum())
    chamber_mean = rng.normal(0, 1, size=(N_CHAMBERS, N_FINGERPRINTS))
    scan_effect = rng.normal(0, SCAN_STD_NM, 2)
    mark_effect = rng.normal(0, MARK_STD_NM, (n_m, 2))
    interaction = rng.normal(0, INTERACTION_STD_NM, (n_m, 2))
    mark_effect -= mark_effect.mean(axis=0)
    interaction -= interaction.mean(axis=0)

    frames = []
    for w in range(n_wafers):
        lot, slot = divmod(w, WAFERS_PER_PRODUCTION_LOT)
        if slot == 0:
            lot_shift = rng.normal(0, 0.5, N_FINGERPRINTS)
        score = 0.7 * chamber_mean[slot % N_CHAMBERS] + lot_shift + rng.normal(0, 0.5, N_FINGERPRINTS)
        shared = shared_modes @ score / np.sqrt(N_FINGERPRINTS)           # 二乗平均がほぼ1
        own = smooth @ (own_weight[:, None] * rng.normal(0, 1, (smooth.shape[1], 2)))
        field = FIELD_STD_NM * (np.sqrt(shared_ratio) * shared + np.sqrt(1 - shared_ratio) * own)
        value = field.reshape(n_s, n_m, 2)
        mag = rng.normal(0, INTRA_STD_NM_PER_MM, 4)                       # Mx, My, Rx, Ry
        value[..., 0] += mag[0] * uv[None, :, 0] - mag[2] * uv[None, :, 1]
        value[..., 1] += mag[1] * uv[None, :, 1] + mag[3] * uv[None, :, 0]
        jitter = lambda size, shape: rng.normal(0, size * QUALITATIVE_JITTER, shape)
        value += sign[:, None, None] * (scan_effect + jitter(SCAN_STD_NM, 2))
        value += (mark_effect + jitter(MARK_STD_NM, (n_m, 2)))[None]
        value += sign[:, None, None] * (interaction + jitter(INTERACTION_STD_NM, (n_m, 2)))[None]
        value += rng.normal(0, SHOT_NOISE_NM, (n_s, 1, 2)) + rng.normal(0, MARK_NOISE_NM, (n_s, n_m, 2))
        frames.append(_to_rows(value, centers, uv, direction, f"PROD{lot + 1:02d}-{slot + 1:02d}",
                               BASE_TIME + pd.Timedelta(hours=8 * lot), rng))
    return pd.concat(frames, ignore_index=True)


def _to_rows(value, centers, uv, direction, wafer_id, when, rng) -> pd.DataFrame:
    """1 Wafer 分の値を標準の項目の表にする（外れ値・未計測・重複を混ぜる）。"""
    n_s, n_m = value.shape[:2]
    shot, mark = (a.ravel() for a in np.meshgrid(np.arange(n_s), np.arange(n_m), indexing="ij"))
    meas = value.reshape(-1, 2).copy()
    outlier = rng.random(len(meas)) < OUTLIER_RATE
    meas[outlier, 0] += rng.choice([-1, 1], outlier.sum()) * OUTLIER_SIZE_NM
    missing = rng.random(meas.shape) < MISSING_RATE
    meas[missing] = 0.0
    frame = pd.DataFrame({
        "Wafer": wafer_id, "DateTime": when, "shotNo": shot + 1, "Direction": direction[shot],
        "Xmm": centers[shot, 0], "Ymm": centers[shot, 1], "Radius": np.hypot(*centers[shot].T),
        "markNo": mark + 1, "markXmm": uv[mark, 0], "markYmm": uv[mark, 1],
        "measX": meas[:, 0].round(3), "measY": meas[:, 1].round(3),
        "StsX": np.where(missing[:, 0], -1, 0), "StsY": np.where(missing[:, 1], -1, 0),
    })
    dup = frame[rng.random(len(frame)) < DUPLICATE_RATE].copy()
    dup.loc[dup["StsX"] == 0, "measX"] += rng.normal(0, MARK_NOISE_NM, int((dup["StsX"] == 0).sum())).round(3)
    return pd.concat([frame, dup], ignore_index=True)


SCENARIOS = {"production": "量産を想定（多数のモード＋Scan×Mark の交互作用）", "simple": "単純な条件（低次の傾向、交互作用なし）"}


def generate_scenario(name: str, n_wafers: int, seed: int = 0, shared_ratio: float = 0.5) -> pd.DataFrame:
    if name == "production":
        return generate_production(n_wafers, seed, shared_ratio)
    if name == "simple":
        return generate(n_wafers, seed)
    raise ValueError(f"不明な模擬データの条件: {name}")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("demo_overlay.xlsx")
    generate_production().to_excel(out, index=False)
    print(f"保存しました: {out}")
