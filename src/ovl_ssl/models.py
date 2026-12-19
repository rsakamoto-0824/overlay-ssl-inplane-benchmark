"""U-Net と Point Transformer、モデルを作る入口。MAE・PointMAE は masked_autoencoders.py。

どちらも入力 [B, N, F]（トークン特徴）→ 出力 [B, N, O] の形にそろえる。
- Point Transformer: 位置の近い K 点との間でベクトル注意（Zhao et al., 2021 の Point Transformer 層）
- U-Net: トークンを2次元格子に並べて畳み込み、出力を元のトークン位置から取り出す
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .masked_autoencoders import MaskedAutoencoder, PointMAE
from .representation import Geometry

GROUP_NORM_GROUPS = 8


def knn_index(positions: torch.Tensor, k: int) -> torch.Tensor:
    """各点に近い k 点（自分を含む）の番号 [N, k]。"""
    k = min(k, positions.shape[0])
    dist = torch.cdist(positions, positions)
    return dist.topk(k, largest=False).indices


class PointTransformerLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.pos_mlp = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.attn_mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor, positions: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)               # [B,N,C]
        k_nb, v_nb = k[:, neighbors], v[:, neighbors]                    # [B,N,K,C]
        rel = positions[:, None, :] - positions[neighbors]               # [N,K,2]
        delta = self.pos_mlp(rel)                                        # [N,K,C]
        logits = self.attn_mlp(q[:, :, None, :] - k_nb + delta)
        weight = logits.softmax(dim=2)                                   # 近傍方向に正規化（チャネルごと）
        return (weight * (v_nb + delta)).sum(dim=2)


class PointTransformerBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = PointTransformerLayer(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x, positions, neighbors):
        x = x + self.attn(self.norm1(x), positions, neighbors)
        return x + self.ffn(self.norm2(x))


class PointTransformerModel(nn.Module):
    def __init__(self, in_features: int, out_features: int, geometry: Geometry,
                 dim: int = 64, blocks: int = 4, neighbors: int = 16):
        super().__init__()
        self.register_buffer("positions", geometry.positions.clone())
        self.register_buffer("neighbors", knn_index(geometry.positions, neighbors))
        self.embed = nn.Sequential(nn.Linear(in_features, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([PointTransformerBlock(dim) for _ in range(blocks)])
        # 面内の大きな傾向を伝えるため、全点の平均を各点に足す（Wafer 全体の情報）
        self.global_mix = nn.Linear(dim, dim)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out_features))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for i, block in enumerate(self.blocks):
            x = block(x, self.positions, self.neighbors)
            if i == max(0, len(self.blocks) // 2 - 1):
                x = x + self.global_mix(x.mean(dim=1, keepdim=True))
        return self.head(x)


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        groups = min(GROUP_NORM_GROUPS, c_out)
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(groups, c_out), nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(groups, c_out), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNetModel(nn.Module):
    def __init__(self, in_features: int, out_features: int, geometry: Geometry, dim: int = 64, depth: int = 2):
        super().__init__()
        self.register_buffer("grid_rc", geometry.grid_rc.clone())
        self.grid_shape = geometry.grid_shape
        self.depth = depth
        c_in = in_features + 1                      # +1 は「ここに点がある」チャネル
        widths = [dim * (2 ** i) for i in range(depth + 1)]
        self.down = nn.ModuleList()
        prev = c_in
        for w in widths:
            self.down.append(ConvBlock(prev, w))
            prev = w
        self.up = nn.ModuleList()
        self.up_conv = nn.ModuleList()
        for w_skip, w_deep in zip(reversed(widths[:-1]), reversed(widths[1:])):
            self.up.append(nn.ConvTranspose2d(w_deep, w_skip, 2, stride=2))
            self.up_conv.append(ConvBlock(2 * w_skip, w_skip))
        self.head = nn.Conv2d(widths[0], out_features, 1)

    def _to_grid(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, f = tokens.shape
        mult = 2 ** self.depth
        h = -(-self.grid_shape[0] // mult) * mult    # 2^depth の倍数に切り上げ
        w = -(-self.grid_shape[1] // mult) * mult
        grid = tokens.new_zeros(b, f + 1, h, w)
        r, c = self.grid_rc[:, 0], self.grid_rc[:, 1]
        grid[:, :f, r, c] = tokens.transpose(1, 2)
        grid[:, f, r, c] = 1.0
        return grid

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self._to_grid(tokens)
        skips = []
        for i, block in enumerate(self.down):
            x = block(x)
            if i < self.depth:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for up, conv in zip(self.up, self.up_conv):
            x = up(x)
            x = conv(torch.cat([x, skips.pop()], dim=1))
        out = self.head(x)                                           # [B,O,H,W]
        return out[:, :, self.grid_rc[:, 0], self.grid_rc[:, 1]].transpose(1, 2)


def build_model(name: str, in_features: int, out_features: int, geometry: Geometry, train_settings) -> nn.Module:
    t = train_settings
    if name == "point_transformer":
        return PointTransformerModel(in_features, out_features, geometry, dim=t.hidden_dim,
                                     blocks=t.pt_blocks, neighbors=t.pt_neighbors)
    if name == "unet":
        return UNetModel(in_features, out_features, geometry, dim=t.unet_base_channels, depth=t.unet_depth)
    if name == "mae":
        return MaskedAutoencoder(in_features, out_features, geometry, dim=t.mae_dim, depth=t.mae_depth,
                                 heads=t.mae_heads, decoder_dim=t.mae_decoder_dim, decoder_depth=t.mae_decoder_depth)
    if name == "pointmae":
        return PointMAE(in_features, out_features, geometry, dim=t.pmae_dim, depth=t.pmae_depth, heads=t.pmae_heads,
                        decoder_depth=t.pmae_decoder_depth, groups=t.pmae_groups, group_size=t.pmae_group_size)
    raise ValueError(f"不明なモデル: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
