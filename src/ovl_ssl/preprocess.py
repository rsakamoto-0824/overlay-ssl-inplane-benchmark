"""前処理：未計測・Wafer外の除外、重複の平均、Shot配列の統一、異常値の除外。

結果は Wafer × Shot × Mark × (X, Y) の配列（WaferDataset）にまとめる。
未計測・除外した点は NaN とし、ゼロや有効値としては扱わない。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (
    COORD_ROUND_DECIMALS, MAD_TO_SIGMA, OUTLIER_EDGE_ZONE_MM, OUTLIER_NEIGHBOR_SHOTS, RADIUS_CHECK_TOLERANCE_MM,
    STATUS_VALID, WAFER_RADIUS_LIMIT_MM, PreprocessSettings,
)

DUPLICATE_KEYS = ["Wafer", "DateTime", "Xmm", "Ymm", "markXmm", "markYmm"]
AXES = ("X", "Y")


@dataclass
class WaferDataset:
    """前処理後のデータ。配列の並びは [Wafer, Shot, Mark, 軸]。"""

    wafers: pd.DataFrame            # Wafer, Lot, DateTime, valid_ratio
    shot_xy: np.ndarray             # [S, 2] Shot 中心 (mm)
    mark_uv: np.ndarray             # [M, 2] Mark のShot内座標 (mm)
    shot_no: np.ndarray             # [S] 代表の shotNo
    direction: np.ndarray           # [W, S] スキャン方向 +1 / -1 / 0（不明）
    values: np.ndarray              # [W, S, M, 2] nm、無効は NaN
    log: dict = field(default_factory=dict)
    outliers: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def mark_xy(self) -> np.ndarray:
        """[S, M, 2] Wafer 中心基準の Mark 座標（解析座標）。"""
        return self.shot_xy[:, None, :] + self.mark_uv[None, :, :]

    @property
    def valid(self) -> np.ndarray:
        return ~np.isnan(self.values)

    def subset(self, wafer_index: np.ndarray) -> "WaferDataset":
        idx = np.asarray(wafer_index, dtype=int)
        return WaferDataset(
            wafers=self.wafers.iloc[idx].reset_index(drop=True),
            shot_xy=self.shot_xy, mark_uv=self.mark_uv, shot_no=self.shot_no,
            direction=self.direction[idx], values=self.values[idx],
            log=self.log, outliers=self.outliers,
        )


def preprocess(table: pd.DataFrame, settings: PreprocessSettings) -> WaferDataset:
    log: dict = {"input_rows": int(len(table)),
                 "dropped_bad_coordinate_rows": int(table.attrs.get("dropped_bad_coordinate_rows", 0))}
    df = table.copy()

    # 1) ステータスが有効（0）でない計測値は未計測として NaN にする
    df.loc[df["StsX"] != STATUS_VALID, "measX"] = np.nan
    df.loc[df["StsY"] != STATUS_VALID, "measY"] = np.nan
    log["invalid_status_x"] = int((table["StsX"] != STATUS_VALID).sum())
    log["invalid_status_y"] = int((table["StsY"] != STATUS_VALID).sum())

    # 2) Radius の整合性確認（入力にある場合のみ）
    computed_radius = np.hypot(df["Xmm"], df["Ymm"])
    if "Radius" in df.columns:
        diff = (df["Radius"] - computed_radius).abs()
        log["radius_mismatch_rows"] = int((diff > RADIUS_CHECK_TOLERANCE_MM).sum())

    # 3) 解析座標で r < 150 mm の点だけを使う
    x_abs = df["Xmm"] + df["markXmm"]
    y_abs = df["Ymm"] + df["markYmm"]
    inside = np.hypot(x_abs, y_abs) < WAFER_RADIUS_LIMIT_MM
    log["outside_wafer_rows"] = int((~inside).sum())
    df = df.loc[inside].copy()

    # 4) 重複行は X・Y それぞれ平均（NaN は除いて平均）
    before = len(df)
    for col in ["Xmm", "Ymm", "markXmm", "markYmm"]:
        df[col] = df[col].round(COORD_ROUND_DECIMALS)
    agg = {c: "first" for c in df.columns if c not in DUPLICATE_KEYS}
    agg.update({"measX": "mean", "measY": "mean"})
    df = df.groupby(DUPLICATE_KEYS, as_index=False, dropna=False).agg(agg)
    log["duplicate_rows_merged"] = int(before - len(df))

    dataset = _to_array(df, log)
    _remove_outliers(dataset, settings)
    _drop_sparse_wafers(dataset, settings.min_valid_ratio)
    return dataset


def _to_array(df: pd.DataFrame, log: dict) -> WaferDataset:
    """全 Wafer 共通の Shot 配列・Mark 配置に並べる。欠けた位置は NaN。"""
    shots = df[["Xmm", "Ymm"]].drop_duplicates().sort_values(["Ymm", "Xmm"], ascending=[False, True])
    marks = df[["markXmm", "markYmm"]].drop_duplicates().sort_values(
        ["markYmm", "markXmm"], ascending=[False, True])
    shot_index = {tuple(v): i for i, v in enumerate(shots.to_numpy())}
    mark_index = {tuple(v): i for i, v in enumerate(marks.to_numpy())}

    wafer_info = (df.groupby("Wafer", sort=False)
                    .agg(DateTime=("DateTime", "min"))
                    .reset_index())
    if "Lot" in df.columns:
        lots = df.groupby("Wafer")["Lot"].first()
        wafer_info["Lot"] = wafer_info["Wafer"].map(lots)
    else:
        # Lot 列が無い場合は Wafer ID の最後の "-" より前を Lot とみなす
        wafer_info["Lot"] = wafer_info["Wafer"].str.rsplit("-", n=1).str[0]
    wafer_info = wafer_info.sort_values(["DateTime", "Wafer"]).reset_index(drop=True)
    wafer_index = {w: i for i, w in enumerate(wafer_info["Wafer"])}

    n_w, n_s, n_m = len(wafer_info), len(shots), len(marks)
    values = np.full((n_w, n_s, n_m, 2), np.nan)
    direction = np.zeros((n_w, n_s))
    w_i = df["Wafer"].map(wafer_index).to_numpy()
    s_i = np.array([shot_index[(x, y)] for x, y in zip(df["Xmm"], df["Ymm"])])
    m_i = np.array([mark_index[(x, y)] for x, y in zip(df["markXmm"], df["markYmm"])])
    values[w_i, s_i, m_i, 0] = df["measX"].to_numpy(float)
    values[w_i, s_i, m_i, 1] = df["measY"].to_numpy(float)
    # Direction 1 → +1, 2 → -1（それ以外は 0）
    dir_code = df["Direction"].to_numpy()
    direction[w_i, s_i] = np.where(dir_code == 1, 1.0, np.where(dir_code == 2, -1.0, 0.0))

    shot_no = df.groupby(["Xmm", "Ymm"])["shotNo"].agg(lambda s: s.mode().iat[0])
    shot_no_arr = np.array([shot_no.loc[tuple(v)] for v in shots.to_numpy()])

    log.update({"wafers": n_w, "shots": n_s, "marks_per_shot": n_m,
                "points_after_merge": int(len(df))})
    return WaferDataset(wafers=wafer_info, shot_xy=shots.to_numpy(float), mark_uv=marks.to_numpy(float),
                        shot_no=shot_no_arr, direction=direction, values=values, log=log)


def robust_z(residual: np.ndarray) -> np.ndarray:
    """中央値と MAD による頑健な z 値（NaN は無視）。"""
    med = np.nanmedian(residual)
    mad = np.nanmedian(np.abs(residual - med)) * MAD_TO_SIGMA
    if not np.isfinite(mad) or mad <= 0:
        return np.zeros_like(residual)
    return (residual - med) / mad


def neighbor_median_residual(values: np.ndarray, shot_xy: np.ndarray,
                             n_neighbors: int = OUTLIER_NEIGHBOR_SHOTS) -> np.ndarray:
    """同じ Mark 番号の近傍 Shot の中央値との差。values: [S, M] → [S, M]。

    4点計測では Shot 内の線形6パラ残差だと外れ値の位置を特定できないため、
    隣の Shot の同じ Mark と比べる。
    """
    dist = np.linalg.norm(shot_xy[:, None, :] - shot_xy[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    k = min(n_neighbors, len(shot_xy) - 1)
    neighbors = np.argsort(dist, axis=1)[:, :k]          # [S, k]
    ref = np.nanmedian(values[neighbors], axis=1)        # [S, M]
    return values - ref


def zoned_robust_z(residual: np.ndarray, edge_zone: np.ndarray) -> np.ndarray:
    """内側と外周で別々に頑健 z を計算する。外周は近傍との差が本来大きいため。"""
    z = np.zeros_like(residual)
    for zone in (edge_zone, ~edge_zone):
        if zone.any():
            z[zone] = robust_z(residual[zone])
    return z


def _remove_outliers(ds: WaferDataset, settings: PreprocessSettings) -> None:
    records = []
    edge_zone = np.hypot(ds.mark_xy[..., 0], ds.mark_xy[..., 1]) >= OUTLIER_EDGE_ZONE_MM   # [S, M]
    for w in range(ds.values.shape[0]):
        for axis in range(2):
            vals = ds.values[w, :, :, axis]
            flag = np.zeros_like(vals, dtype=bool)
            score = np.full_like(vals, np.nan)
            if settings.outlier_method == "raw_mad":
                score = robust_z(vals)
            elif settings.outlier_method == "neighbor_median":
                score = zoned_robust_z(neighbor_median_residual(vals, ds.shot_xy), edge_zone)
            if settings.outlier_method != "none":
                flag |= np.abs(np.nan_to_num(score)) > settings.outlier_z
            if settings.abs_limit_nm > 0:
                flag |= np.abs(np.nan_to_num(vals)) > settings.abs_limit_nm
            flag &= ~np.isnan(vals)
            for s, m in zip(*np.nonzero(flag)):
                records.append({
                    "Wafer": ds.wafers.at[w, "Wafer"], "shotNo": int(ds.shot_no[s]), "markIndex": int(m) + 1,
                    "axis": AXES[axis], "x_mm": float(ds.shot_xy[s, 0] + ds.mark_uv[m, 0]),
                    "y_mm": float(ds.shot_xy[s, 1] + ds.mark_uv[m, 1]),
                    "value_nm": float(vals[s, m]), "robust_z": float(score[s, m]),
                })
            vals[flag] = np.nan
    ds.outliers = pd.DataFrame(records, columns=["Wafer", "shotNo", "markIndex", "axis", "x_mm", "y_mm",
                                                  "value_nm", "robust_z"])
    ds.log["outlier_points"] = len(records)
    ds.log["outlier_method"] = settings.outlier_method


def _drop_sparse_wafers(ds: WaferDataset, min_ratio: float) -> None:
    ratio = ds.valid.reshape(len(ds.wafers), -1).mean(axis=1)
    ds.wafers["valid_ratio"] = ratio
    keep = ratio >= min_ratio
    ds.log["dropped_sparse_wafers"] = ds.wafers.loc[~keep, "Wafer"].tolist()
    if not keep.any():
        raise ValueError("有効点の割合が基準を満たす Wafer がありません。前処理の設定を見直してください。")
    ds.wafers = ds.wafers.loc[keep].reset_index(drop=True)
    ds.values = ds.values[keep]
    ds.direction = ds.direction[keep]
    ds.log["wafers_used"] = int(keep.sum())


def summary_table(ds: WaferDataset) -> pd.DataFrame:
    """Wafer ごとの有効点数と平均・3σ（画面とExcel出力用）。"""
    rows = []
    for w in range(len(ds.wafers)):
        row = {"Wafer": ds.wafers.at[w, "Wafer"], "Lot": ds.wafers.at[w, "Lot"],
               "DateTime": ds.wafers.at[w, "DateTime"], "valid_ratio": round(float(ds.wafers.at[w, "valid_ratio"]), 4)}
        for axis, name in enumerate(AXES):
            v = ds.values[w, :, :, axis]
            row[f"n_{name}"] = int((~np.isnan(v)).sum())
            row[f"mean_{name}_nm"] = round(float(np.nanmean(v)), 3)
            row[f"3sigma_{name}_nm"] = round(float(3 * np.nanstd(v)), 3)
        rows.append(row)
    return pd.DataFrame(rows)
