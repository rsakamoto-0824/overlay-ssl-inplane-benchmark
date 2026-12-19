"""Wafer Map を面で塗るための、Mark ごとの受け持ち範囲（四角）の計算。"""

from __future__ import annotations

import numpy as np

DEFAULT_PITCH_MM = 26.0
ROUND_DECIMALS = 3


def _pitch(centers: np.ndarray) -> float:
    """Shot 中心の並びから間隔を求める。"""
    unique = np.unique(np.round(centers, ROUND_DECIMALS))
    gaps = np.diff(unique)
    gaps = gaps[gaps > 1.0]          # 座標のわずかなずれを間隔と間違えないため
    return float(gaps.min()) if len(gaps) else DEFAULT_PITCH_MM


def _intervals(offsets: np.ndarray, pitch: float) -> np.ndarray:
    """Mark のShot内座標ごとに、隣の Mark との中間までを範囲とする。端は Shot の端まで。"""
    unique = np.unique(np.round(offsets, ROUND_DECIMALS))
    half = max(pitch / 2, float(np.abs(unique).max()))
    edges = np.concatenate([[-half], (unique[:-1] + unique[1:]) / 2, [half]])
    index = np.searchsorted(unique, np.round(offsets, ROUND_DECIMALS))
    return np.stack([edges[index], edges[index + 1]], axis=1)


def mark_tiles(shot_xy: np.ndarray, mark_uv: np.ndarray) -> np.ndarray:
    """[S*M, 4] = (x0, y0, x1, y1) mm。"""
    u = _intervals(mark_uv[:, 0], _pitch(shot_xy[:, 0]))
    v = _intervals(mark_uv[:, 1], _pitch(shot_xy[:, 1]))
    local = np.column_stack([u[:, 0], v[:, 0], u[:, 1], v[:, 1]])
    return (np.tile(shot_xy, 2)[:, None, :] + local[None]).reshape(-1, 4)
