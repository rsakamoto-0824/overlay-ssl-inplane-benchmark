"""入力パターン①②③の作り方と、隠す位置（マスク）の作り方。

どのパターンも「トークン（点）ごとの特徴量 [B, N, F]」を作り、モデルの出力 [B, N, O] を
Mark 単位の予測値 [B, S, M, 2] に戻す。評価はすべて Mark 単位の計測値で行うので、
パターンが違っても同じ物差しで比べられる。

- ① mark   : トークン = Mark（N = S*M）。特徴 = 計測値X,Y・観測フラグ・Mark番号(one-hot)
- ② shot6  : トークン = Shot（N = S）。特徴 = 見えている Mark から計算した6パラ・有効フラグ
- ③ shotch : トークン = Shot（N = S）。特徴 = Mark ごとの計測値X,Y と観測フラグをチャネルに並べる
- スキャン方向（任意）: Direction 1 → +1、2 → -1 を1チャネル追加

U-Net 用には、トークンを2次元の格子（Shot格子、①は Shot 格子を Mark 配置で細分化）に並べる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import COORD_SCALE_MM
from .shot_linear import fit_shot_params, params_to_marks

GRID_ROUND_MM = 0.01       # 格子の行・列を決めるときの丸め


@dataclass
class Geometry:
    """トークンの位置（Point Transformer 用）と格子位置（U-Net 用）。"""

    positions: torch.Tensor     # [N, 2] 正規化座標
    grid_rc: torch.Tensor       # [N, 2] 格子の (行, 列)
    grid_shape: tuple[int, int]
    measured: int = 0           # 特徴量の先頭から何列が計測に由来するか（値＋観測フラグ）。残りは位置・Mark番号・スキャン方向
    flags: tuple[int, int] = (0, 0)     # そのうち観測フラグの列の範囲


def _rank(values: np.ndarray, descending: bool = False) -> tuple[np.ndarray, int]:
    keys = np.round(values / GRID_ROUND_MM).astype(np.int64)
    unique = np.unique(keys)
    if descending:
        unique = unique[::-1]
    lookup = {k: i for i, k in enumerate(unique)}
    return np.array([lookup[k] for k in keys]), len(unique)


class Representation:
    """入力パターンごとの特徴量の作成とデコード。"""

    def __init__(self, name: str, shot_xy: np.ndarray, mark_uv: np.ndarray, use_scan: bool):
        if name not in ("mark", "shot6", "shotch"):
            raise ValueError(f"不明な入力パターン: {name}")
        self.name = name
        self.use_scan = use_scan
        self.n_shots = len(shot_xy)
        self.n_marks = len(mark_uv)
        self.mark_uv = torch.tensor(mark_uv, dtype=torch.float32)
        # ②の6パラを値と同じ大きさにそろえるための Mark の広がり（mm）
        self.uv_extent = torch.tensor(np.maximum(np.abs(mark_uv).max(axis=0), 1e-6), dtype=torch.float32)
        self.geometry = self._build_geometry(shot_xy, mark_uv)

    # ---- 形の情報 ----
    @property
    def n_tokens(self) -> int:
        return self.n_shots * self.n_marks if self.name == "mark" else self.n_shots

    @property
    def in_features(self) -> int:
        base = {"mark": 4 + self.n_marks, "shot6": 8, "shotch": 4 * self.n_marks}[self.name]
        return base + 3 + (1 if self.use_scan else 0)     # +3 は位置 (x, y, r)

    @property
    def out_features(self) -> int:
        return {"mark": 2, "shot6": 6, "shotch": 2 * self.n_marks}[self.name]

    def _build_geometry(self, shot_xy: np.ndarray, mark_uv: np.ndarray) -> Geometry:
        row, n_rows = _rank(shot_xy[:, 1], descending=True)
        col, n_cols = _rank(shot_xy[:, 0])
        if self.name != "mark":
            pos = shot_xy / COORD_SCALE_MM
            rc = np.stack([row, col], axis=1)
            shape = (n_rows, n_cols)
        else:
            m_row, n_sub_r = _rank(mark_uv[:, 1], descending=True)
            m_col, n_sub_c = _rank(mark_uv[:, 0])
            if len({(r, c) for r, c in zip(m_row, m_col)}) != len(mark_uv):
                raise ValueError("Mark 配置が格子に並ばないため、①を U-Net 用の画像にできません。")
            rc = np.stack([
                (row[:, None] * n_sub_r + m_row[None, :]).reshape(-1),
                (col[:, None] * n_sub_c + m_col[None, :]).reshape(-1),
            ], axis=1)
            pos = (shot_xy[:, None, :] + mark_uv[None, :, :]).reshape(-1, 2) / COORD_SCALE_MM
            shape = (n_rows * n_sub_r, n_cols * n_sub_c)
        values, flags = {"mark": (2, 2), "shot6": (6, 2), "shotch": (2 * self.n_marks, 2 * self.n_marks)}[self.name]
        return Geometry(torch.tensor(pos, dtype=torch.float32), torch.tensor(rc, dtype=torch.long), shape,
                        measured=values + flags, flags=(values, values + flags))

    # ---- 特徴量 ----
    def encode(self, values: torch.Tensor, visible: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """values（正規化済み）[B,S,M,2], visible [B,S,M,2], direction [B,S] → [B,N,F]。"""
        b = values.shape[0]
        clean = torch.where(visible, values, torch.zeros_like(values))
        vis = visible.float()
        if self.name == "mark":
            onehot = torch.eye(self.n_marks).expand(b, self.n_shots, -1, -1)
            feat = torch.cat([clean, vis, onehot], dim=-1).reshape(b, self.n_tokens, -1)
            dir_tok = direction[:, :, None].expand(-1, -1, self.n_marks).reshape(b, -1, 1)
        elif self.name == "shot6":
            params, ok = fit_shot_params(clean, visible, self.mark_uv)
            params = self._scale_params(params)   # 解けない Shot は 0（ok=0 で区別）
            feat = torch.cat([params, ok.float()], dim=-1)
            dir_tok = direction[:, :, None]
        else:
            feat = torch.cat([clean.reshape(b, self.n_shots, -1), vis.reshape(b, self.n_shots, -1)], dim=-1)
            dir_tok = direction[:, :, None]
        pos = self.geometry.positions
        pos_feat = torch.cat([pos, pos.norm(dim=-1, keepdim=True)], dim=-1).expand(b, -1, -1)
        parts = [feat, pos_feat] + ([dir_tok] if self.use_scan else [])
        return torch.cat(parts, dim=-1)

    def decode(self, output: torch.Tensor) -> torch.Tensor:
        """モデル出力 [B,N,O] → Mark 単位の予測 [B,S,M,2]（正規化済みの単位）。"""
        b = output.shape[0]
        if self.name == "mark":
            return output.reshape(b, self.n_shots, self.n_marks, 2)
        if self.name == "shot6":
            return params_to_marks(self._unscale_params(output), self.mark_uv)
        return output.reshape(b, self.n_shots, self.n_marks, 2)

    # Mx, My, Rx, Ry は Mark の広がりを掛けて、Tx, Ty と同じ大きさにする
    def _param_scale(self) -> torch.Tensor:
        lu, lv = self.uv_extent[0], self.uv_extent[1]
        return torch.stack([torch.tensor(1.0), torch.tensor(1.0), lu, lv, lv, lu])

    def _scale_params(self, params: torch.Tensor) -> torch.Tensor:
        return params * self._param_scale()

    def _unscale_params(self, scaled: torch.Tensor) -> torch.Tensor:
        return scaled / self._param_scale()


# ---- 隠す位置（自己教師あり学習の課題・回帰の評価） ----
@dataclass
class SamplingPlan:
    """全 Wafer 共通の計測計画。priority は計測する順番（0 が最初）、fixed は計測する Shot を直接指定した場合。"""

    priority: torch.Tensor              # [S]
    fixed: torch.Tensor | None = None   # [S] bool


def make_sampling_plan(shot_xy: np.ndarray, shot_no: np.ndarray, plan_shots: list[int]) -> SamplingPlan:
    """中心から始めて、すでに選んだ Shot から最も遠い Shot を順に選ぶ（均等な配置）。"""
    n = len(shot_xy)
    chosen = [int(np.argmin(np.hypot(*shot_xy.T)))]
    nearest = np.linalg.norm(shot_xy - shot_xy[chosen[0]], axis=1)
    while len(chosen) < n:
        nearest[chosen] = -1.0
        chosen.append(int(np.argmax(nearest)))
        nearest = np.minimum(nearest, np.linalg.norm(shot_xy - shot_xy[chosen[-1]], axis=1))
    priority = np.empty(n, dtype=np.int64)
    priority[chosen] = np.arange(n)
    fixed = None
    if plan_shots:
        unknown = sorted(set(plan_shots) - {int(v) for v in shot_no})
        if unknown:
            raise ValueError(f"計測計画の shotNo がデータにありません: {unknown}")
        fixed = torch.tensor(np.isin(shot_no, plan_shots))
        if bool(fixed.all()):
            raise ValueError("計測計画に全 Shot が入っています。推定する Shot が残るように減らしてください。")
    return SamplingPlan(torch.tensor(priority), fixed)


def make_hidden(valid: torch.Tensor, mode: str, ratio: float, generator: torch.Generator,
                plan: SamplingPlan | None = None) -> torch.Tensor:
    """valid [B,S,M,2] から隠す位置 [B,S,M,2] を作る。X・Y は同じ位置を隠す。

    mode = "shot": 有効な点を持つ Shot のうち ratio を丸ごと隠す（Wafer ごとに違う位置）
    mode = "mark": 有効な Mark のうち ratio を隠す
    mode = "plan": 計測計画の順番が遅い Shot を ratio だけ隠す（全 Wafer 同じ位置）。計画を直接指定したときは ratio を使わない
    どの Wafer でも最低1つは隠し、最低1つは見えるようにする。
    """
    any_valid_mark = valid.any(dim=-1)                       # [B,S,M]
    if mode in ("shot", "plan"):
        unit_valid = any_valid_mark.any(dim=-1)              # [B,S]
    elif mode == "mark":
        unit_valid = any_valid_mark                          # [B,S,M]
    else:
        raise ValueError(f"不明な隠し方: {mode}")
    flat_valid = unit_valid.reshape(unit_valid.shape[0], -1)
    n_valid = flat_valid.sum(dim=1)
    if mode == "plan":
        if plan is None:
            raise ValueError("計測計画が渡されていません。")
        # 小さいほど先に隠す：計画の後ろの Shot から隠す。直接指定した Shot は最後まで残す
        scores = 1.0 - (plan.priority.float() + 1) / (len(plan.priority) + 1)
        if plan.fixed is not None:
            scores = torch.where(plan.fixed, scores * 0.01 + 1.0, scores)
        scores = scores.expand(flat_valid.shape).clone()
    else:
        scores = torch.rand(flat_valid.shape, generator=generator)
    scores = torch.where(flat_valid, scores, torch.full_like(scores, 2.0))   # 無効は選ばない
    if mode == "plan" and plan.fixed is not None:
        n_hide = (flat_valid & ~plan.fixed).sum(dim=1)
    else:
        n_hide = (n_valid.float() * ratio).round().long()
    n_hide = torch.minimum(torch.clamp(n_hide, min=1), torch.clamp(n_valid - 1, min=0))
    rank = scores.argsort(dim=1).argsort(dim=1)
    hidden = (rank < n_hide[:, None]).reshape(unit_valid.shape)
    if mode != "mark":
        hidden = hidden[:, :, None].expand_as(any_valid_mark)
    return hidden[..., None].expand_as(valid) & valid
