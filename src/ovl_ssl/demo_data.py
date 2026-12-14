"""動作確認用の模擬データ（実データ・社内データは使わない）。

面内傾向（低次多項式＋外周の巻き上がり）＋ Shot 内線形成分 ＋ Mark 番号ごとの Offset
＋ スキャン方向の差 ＋ ノイズ。未計測（Sts=-1）、外れ値、重複行も少し混ぜる。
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


if __name__ == "__main__":
    import sys
    from pathlib import Path

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("demo_overlay.xlsx")
    generate().to_excel(out, index=False)
    print(f"保存しました: {out}")
