"""Masked Autoencoder（MAE、He et al. 2022）と PointMAE（Pang et al. 2022）を面内推定に合わせたもの。

共通の考え方：エンコーダは「見えているトークンだけ」を処理し、デコーダが「隠した位置の印（マスクトークン）」と
合わせて、隠した位置の値を復元する。元の論文との違いは次のとおり。
- 復元するのは画素や座標ではなく計測値（X・Y）。座標は分かっているので、PointMAE の Chamfer 距離ではなく二乗誤差を使う
- 隠した位置でも、位置・Mark 番号・スキャン方向は計測しなくても分かる情報なので、デコーダに渡す
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .representation import Geometry

POSITION_SCALE = 6.0            # 正規化座標（−1〜1）を Shot の格子と同じくらいの刻みにする
LOWEST_FREQUENCY = 1e-2
PROPAGATION_NEIGHBORS = 3       # PointMAE：グループの特徴を各点へ戻すときに使う近いグループの数（PointNet++ と同じ）
DISTANCE_EPS = 1e-6
MASKED_FILL = -1e4


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        """keep [B,N]：True のトークンだけを参照する（詰め物のトークンを無視する）。"""
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn_mask = None if keep is None else keep[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(y.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))


def sincos_position(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """固定の2次元 sin・cos 位置埋め込み [N, dim]（MAE と同じ考え方）。"""
    quarter = dim // 4
    freq = LOWEST_FREQUENCY ** (torch.arange(quarter) / max(quarter - 1, 1))
    phase = positions[:, :, None] * POSITION_SCALE * freq            # [N,2,quarter]
    return torch.cat([phase.sin(), phase.cos()], dim=-1).reshape(len(positions), dim)


def gather_visible(x: torch.Tensor, visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """見えているトークンを前に詰める。見えている数は Wafer ごとに違うので、足りない分は keep=False の詰め物。"""
    n_max = max(int(visible.sum(dim=1).max()), 1)
    index = visible.int().argsort(dim=1, descending=True, stable=True)[:, :n_max]
    keep = visible.gather(1, index)
    # 1つも見えていない Wafer でも注意の計算が NaN にならないよう、先頭は必ず参照する
    attend = keep.clone()
    attend[:, 0] = True
    return x.gather(1, index[..., None].expand(-1, -1, x.shape[-1])), index, attend


def scatter_back(encoded: torch.Tensor, index: torch.Tensor, visible: torch.Tensor,
                 mask_token: torch.Tensor) -> torch.Tensor:
    """エンコーダの出力を元の位置に戻し、見えていない位置にはマスクトークンを置く。"""
    b, n = visible.shape
    full = encoded.new_zeros(b, n, encoded.shape[-1])
    full = full.scatter(1, index[..., None].expand(-1, -1, encoded.shape[-1]), encoded)
    return torch.where(visible[..., None], full, mask_token)


class MaskedAutoencoder(nn.Module):
    """1 Shot（①では 1 Mark）を画像のパッチ1枚とみなす MAE。"""

    def __init__(self, in_features: int, out_features: int, geometry: Geometry, dim: int = 96, depth: int = 4,
                 heads: int = 4, decoder_dim: int = 64, decoder_depth: int = 2):
        super().__init__()
        self.measured, self.flags = geometry.measured, slice(*geometry.flags)
        n_side = in_features - self.measured
        self.register_buffer("encoder_position", sincos_position(geometry.positions, dim))
        self.register_buffer("decoder_position", sincos_position(geometry.positions, decoder_dim))
        self.patch_embed = nn.Linear(self.measured, dim)
        self.side_embed = nn.Linear(n_side, dim)
        self.encoder = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
        self.encoder_norm = nn.LayerNorm(dim)
        self.to_decoder = nn.Linear(dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(decoder_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder_side = nn.Linear(n_side, decoder_dim)
        self.decoder = nn.ModuleList([TransformerBlock(decoder_dim, heads) for _ in range(decoder_depth)])
        self.head = nn.Sequential(nn.LayerNorm(decoder_dim), nn.Linear(decoder_dim, out_features))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        measured, side = tokens[..., :self.measured], tokens[..., self.measured:]
        visible = tokens[..., self.flags].amax(dim=-1) > 0.5
        x = self.patch_embed(measured) + self.side_embed(side) + self.encoder_position
        x, index, attend = gather_visible(x, visible)
        for block in self.encoder:
            x = block(x, attend)
        x = scatter_back(self.to_decoder(self.encoder_norm(x)), index, visible, self.mask_token)
        x = x + self.decoder_position + self.decoder_side(side)
        for block in self.decoder:
            x = block(x)
        return self.head(x)


def farthest_points(positions: torch.Tensor, count: int) -> torch.Tensor:
    """互いに離れた点を順に選ぶ（Farthest Point Sampling）。計測点の配置は固定なので1回だけ計算する。"""
    chosen = [int(positions.norm(dim=1).argmin())]
    nearest = torch.cdist(positions, positions[chosen]).squeeze(1)
    while len(chosen) < min(count, len(positions)):
        chosen.append(int(nearest.argmax()))
        nearest = torch.minimum(nearest, (positions - positions[chosen[-1]]).norm(dim=1))
    return torch.tensor(chosen)


class MiniPointNet(nn.Module):
    """グループ内の見えている点だけから、点の順番によらない特徴を作る（PointMAE のパッチ埋め込み）。"""

    def __init__(self, in_features: int, dim: int):
        super().__init__()
        self.first = nn.Sequential(nn.Linear(in_features, dim), nn.GELU(), nn.Linear(dim, dim))
        self.second = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, points: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        hidden = ~visible[..., None]                                     # [B,G,K,1]
        x = self.first(points)
        pooled = x.masked_fill(hidden, MASKED_FILL).amax(dim=2, keepdim=True)
        x = self.second(torch.cat([x, pooled.expand_as(x)], dim=-1))
        x = x.masked_fill(hidden, MASKED_FILL).amax(dim=2)
        return torch.where(visible.any(dim=2)[..., None], x, torch.zeros_like(x))


class PointMAE(nn.Module):
    """近い点をまとめたグループをトークンとする点群の MAE。"""

    def __init__(self, in_features: int, out_features: int, geometry: Geometry, dim: int = 96, depth: int = 4,
                 heads: int = 4, decoder_depth: int = 2, groups: int = 64, group_size: int = 16):
        super().__init__()
        positions = geometry.positions
        self.measured, self.flags = geometry.measured, slice(*geometry.flags)
        n_side = in_features - self.measured
        centers = positions[farthest_points(positions, groups)]          # [G,2]
        size = min(group_size, len(positions))
        distance, members = torch.cdist(centers, positions).topk(size, largest=False)
        radius = distance.max().clamp_min(DISTANCE_EPS)
        self.register_buffer("centers", centers)
        self.register_buffer("members", members)                         # [G,K]
        self.register_buffer("relative", (positions[members] - centers[:, None]) / radius)
        near, near_index = torch.cdist(positions, centers).topk(min(PROPAGATION_NEIGHBORS, len(centers)), largest=False)
        weight = 1.0 / (near + DISTANCE_EPS)
        self.register_buffer("near_index", near_index)                   # [N,3]
        self.register_buffer("near_weight", weight / weight.sum(dim=1, keepdim=True))

        self.patch_embed = MiniPointNet(in_features + 2, dim)
        self.encoder_position = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.decoder_position = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.encoder = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
        self.encoder_norm = nn.LayerNorm(dim)
        self.mask_token = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(decoder_depth)])
        self.decoder_norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim + n_side, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(),
                                  nn.Linear(dim, out_features))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        point_visible = tokens[..., self.flags].amax(dim=-1) > 0.5        # [B,N]
        grouped = torch.cat([tokens[:, self.members], self.relative.expand(b, -1, -1, -1)], dim=-1)
        group_visible = point_visible[:, self.members]                    # [B,G,K]
        # 見えている点が1つもないグループだけがマスクされる。隠した点はグループの中でも使わない
        x = self.patch_embed(grouped, group_visible)
        visible = group_visible.any(dim=2)
        position = self.encoder_position(self.centers).expand(b, -1, -1)
        x, index, attend = gather_visible(x, visible)
        position = position.gather(1, index[..., None].expand(-1, -1, position.shape[-1]))
        for block in self.encoder:
            x = block(x + position, attend)                               # PointMAE は各層で位置を足す
        x = scatter_back(self.encoder_norm(x), index, visible, self.mask_token)
        position = self.decoder_position(self.centers)
        for block in self.decoder:
            x = block(x + position)
        x = self.decoder_norm(x)
        spread = (x[:, self.near_index] * self.near_weight[..., None]).sum(dim=2)     # [B,N,D]
        return self.head(torch.cat([spread, tokens[..., self.measured:]], dim=-1))
