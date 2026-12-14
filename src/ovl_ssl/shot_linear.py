"""Shot ごとの線形補正6パラ（Tx, Ty, Mx, My, Rx, Ry）の計算と、Mark位置への戻し。

モデル（u, v は Shot 中心基準の Mark 座標 mm、計測値は nm）:
    dx = Tx + Mx*u - Rx*v
    dy = Ty + My*v + Ry*u
Mx, My, Rx, Ry の単位は nm/mm（= ppm）。X と Y は別々に最小二乗で解く。
各方向で有効な Mark が3点以上、かつ一直線上にないときだけ有効とする。
"""

from __future__ import annotations

import torch

DET_TOLERANCE = 1e-9      # 正規方程式がほぼ特異なら無効扱い


def design_matrices(mark_uv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mark 座標 [M, 2] から X 用・Y 用の計画行列 [M, 3] を作る。"""
    u, v = mark_uv[:, 0], mark_uv[:, 1]
    ones = torch.ones_like(u)
    design_x = torch.stack([ones, u, -v], dim=1)   # Tx, Mx, Rx
    design_y = torch.stack([ones, v, u], dim=1)    # Ty, My, Ry
    return design_x, design_y


def _weighted_solve(design: torch.Tensor, values: torch.Tensor, weights: torch.Tensor):
    """重み付き最小二乗を Shot ごとにまとめて解く。values/weights: [..., M]。"""
    a = design                                                    # [M, 3]
    gram = torch.einsum("...m,mi,mj->...ij", weights, a, a)       # [..., 3, 3]
    rhs = torch.einsum("...m,mi,...m->...i", weights, a, values)  # [..., 3]
    det = torch.linalg.det(gram)
    scale = gram.diagonal(dim1=-2, dim2=-1).prod(-1).clamp_min(1e-12)
    ok = (weights.sum(-1) >= 3) & (det.abs() / scale > DET_TOLERANCE)
    eye = torch.eye(3, dtype=gram.dtype, device=gram.device)
    safe_gram = torch.where(ok[..., None, None], gram, eye.expand_as(gram))
    coef = torch.linalg.solve(safe_gram, rhs.unsqueeze(-1)).squeeze(-1)
    coef = torch.where(ok[..., None], coef, torch.zeros_like(coef))
    return coef, ok


def fit_shot_params(values: torch.Tensor, valid: torch.Tensor, mark_uv: torch.Tensor):
    """values, valid: [..., S, M, 2] → params [..., S, 6]（Tx,Ty,Mx,My,Rx,Ry）, ok [..., S, 2]。"""
    design_x, design_y = design_matrices(mark_uv.to(values.dtype))
    w = valid.to(values.dtype)
    clean = torch.where(valid, values, torch.zeros_like(values))
    coef_x, ok_x = _weighted_solve(design_x, clean[..., 0], w[..., 0])
    coef_y, ok_y = _weighted_solve(design_y, clean[..., 1], w[..., 1])
    params = torch.stack(
        [coef_x[..., 0], coef_y[..., 0], coef_x[..., 1], coef_y[..., 1], coef_x[..., 2], coef_y[..., 2]],
        dim=-1,
    )
    return params, torch.stack([ok_x, ok_y], dim=-1)


def params_to_marks(params: torch.Tensor, mark_uv: torch.Tensor) -> torch.Tensor:
    """params [..., S, 6] → Mark 位置の値 [..., S, M, 2]。"""
    design_x, design_y = design_matrices(mark_uv.to(params.dtype))
    coef_x = params[..., [0, 2, 4]]
    coef_y = params[..., [1, 3, 5]]
    dx = torch.einsum("...i,mi->...m", coef_x, design_x)
    dy = torch.einsum("...i,mi->...m", coef_y, design_y)
    return torch.stack([dx, dy], dim=-1)
