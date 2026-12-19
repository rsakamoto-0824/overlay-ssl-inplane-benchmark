"""自己教師あり事前学習（1段目）と回帰（2段目）の学習。

1段目：学習 Wafer の計測値の一部をランダムに隠し、残りから復元する（答えは計測値そのもので、別のラベルは使わない）。
2段目：実際の使い方と同じ隠し方で、計測した点から計測していない点の値を推定する回帰を学習する。
どちらも損失は「隠した点の二乗誤差」。隠した点の値は入力に入らない。

過学習への対策
- どの段も、検証 RMSE が最良のエポックの重みを使う（MAE の論文は最後の重みを使うが、Wafer 数が少ないと過学習する）
- 水増し：ある Wafer に「別の2枚の差」を足した Wafer を作る。面内傾向は足し合わせで決まるので物理的に不自然でなく、
  平均の傾向（Scan・Mark のずれなど）は変えずにばらつき方だけを増やせる
"""

from __future__ import annotations

import copy
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from .config import TrainSettings
from .representation import Representation, SamplingPlan, make_hidden

GRAD_CLIP_NORM = 1.0
FINAL_LR_RATIO = 0.05
MIN_IMPROVEMENT_NM = 1e-6
PRETRAIN_SEED_OFFSET = 1_000
SUBSET_SEED_OFFSET = 2_000
PREDICT_BATCH = 64          # 検証・テストで一度に計算する Wafer 数
MIN_WAFER_SCALE = 0.1       # Wafer ごとの標準化で割る値の下限（全体の標準偏差に対する倍率）
MIN_MIXED_VALID = 0.8       # 水増しで有効な点がこれより減る Wafer は、水増しせずに使う


class StopRequested(Exception):
    """画面の「中止」で学習を止める。"""


@dataclass
class Part:
    """1区分（学習・検証・テスト）の正規化済みデータ。"""

    values: torch.Tensor        # [W,S,M,2]
    valid: torch.Tensor         # [W,S,M,2] bool
    direction: torch.Tensor     # [W,S]
    per_wafer: bool = False     # モデルに入れる直前に、Wafer ごとの標準化もする

    def take(self, index: torch.Tensor) -> "Part":
        return Part(self.values[index], self.valid[index], self.direction[index], self.per_wafer)

    def __len__(self) -> int:
        return len(self.values)


@dataclass
class Stage:
    name: str                   # pretrain / regression
    epochs: int
    learning_rate: float
    mask_mode: str
    ratio_range: tuple[float, float]
    patience: int | None        # None なら打ち切らない


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.float()
    return ((pred - target) ** 2 * w).sum() / w.sum().clamp_min(1.0)


def pick_device(name: str) -> torch.device:
    """auto なら GPU（NVIDIA か Apple）を使い、なければ CPU。"""
    if name == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "auto" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def visible_statistics(values: torch.Tensor, visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Wafer ごと・X と Y 別の、見えている点だけの平均と標準偏差 [B,1,1,2]。隠した点は使わない。"""
    w = visible.float()
    count = w.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    mean = (values * w).sum(dim=(1, 2), keepdim=True) / count
    variance = ((values - mean) ** 2 * w).sum(dim=(1, 2), keepdim=True) / count
    return mean, variance.sqrt().clamp_min(MIN_WAFER_SCALE)


def forward(model, rep: Representation, part: Part, hidden: torch.Tensor) -> torch.Tensor:
    """推定値 [B,S,M,2]。モデルだけを計算装置に置き、入力の準備と損失は CPU で計算する。"""
    visible = part.valid & ~hidden
    values, offset, scale = part.values, 0.0, 1.0
    if part.per_wafer:
        offset, scale = visible_statistics(values, visible)
        values = (values - offset) / scale
    tokens = rep.encode(values, visible, part.direction)
    device = next(model.parameters()).device
    return rep.decode(model(tokens.to(device)).to(tokens.device)) * scale + offset


def forward_in_batches(model, rep: Representation, part: Part, hidden: torch.Tensor) -> torch.Tensor:
    index = torch.arange(len(part)).split(PREDICT_BATCH)
    return torch.cat([forward(model, rep, part.take(i), hidden[i]) for i in index])


def mix_wafers(batch: Part, pool: Part, strength: float, generator: torch.Generator) -> Part:
    """batch の各 Wafer に、pool から選んだ2枚の差を 0〜strength 倍して足す。"""
    if strength <= 0 or len(pool) < 3:
        return batch
    first, second = (torch.randint(len(pool), (len(batch),), generator=generator) for _ in range(2))
    scale = strength * torch.rand(len(batch), 1, 1, 1, generator=generator)
    # Scan 方向が違う Wafer どうしの差には Scan のずれが混ざるので、3枚の方向がそろう Shot だけで使う
    same = (pool.direction[first] == batch.direction) & (pool.direction[second] == batch.direction)
    valid = batch.valid & pool.valid[first] & pool.valid[second] & same[:, :, None, None]
    usable = valid.flatten(1).sum(dim=1) >= batch.valid.flatten(1).sum(dim=1) * MIN_MIXED_VALID
    valid = torch.where(usable[:, None, None, None], valid, batch.valid)
    mixed = batch.values + scale * (pool.values[first] - pool.values[second])
    values = torch.where(usable[:, None, None, None], mixed, batch.values)
    return Part(torch.where(valid, values, torch.zeros_like(values)), valid, batch.direction, batch.per_wafer)


def stages_for(regime: str, mask_mode: str, ratios: list[float], t: TrainSettings) -> list[Stage]:
    """事前学習は、Shot・計測計画のときは Shot を、Mark のときは Mark をランダムに隠す。

    「事前学習なし」は、事前学習の効果だけを比べられるよう、合計のエポック数と始めの学習率を「あり」とそろえる。
    """
    stages = []
    epochs, learning_rate = t.pretrain_epochs + t.epochs, t.pretrain_learning_rate
    if regime == "pretrain":
        random_mode = "mark" if mask_mode == "mark" else "shot"
        stages.append(Stage("pretrain", t.pretrain_epochs, t.pretrain_learning_rate, random_mode,
                            (t.pretrain_mask_ratio, t.pretrain_mask_ratio), None))
        epochs, learning_rate = t.epochs, t.learning_rate
    ratio_range = (min(ratios), max(ratios)) if t.vary_ratio else (t.mask_ratio, t.mask_ratio)
    stages.append(Stage("regression", epochs, learning_rate, mask_mode, ratio_range, t.patience))
    return stages


def train_model(model, rep: Representation, train: Part, val: Part, val_hidden: list[torch.Tensor],
                std_nm: np.ndarray, stages: list[Stage], plan: SamplingPlan, t: TrainSettings, seed: int,
                on_epoch: Callable[[dict], None], stop_event: threading.Event, epoch_size: int | None = None) -> list[dict]:
    """段を順に学習し、各段の終わりに検証 RMSE が最良の重みへ戻す。学習履歴を返す。

    epoch_size は1エポックで使う Wafer の枚数（省略時は学習 Wafer の枚数）。
    """
    history: list[dict] = []
    for stage in stages:
        data = train
        if stage.name == "regression" and t.finetune_fraction < 1:
            gen = torch.Generator().manual_seed(seed + SUBSET_SEED_OFFSET)
            count = max(1, int(round(len(train) * t.finetune_fraction)))
            data = train.take(torch.randperm(len(train), generator=gen)[:count])
        _run_stage(model, rep, data, val, val_hidden, std_nm, stage, plan, t, seed, history, on_epoch, stop_event,
                   epoch_size or len(train))
    return history


def _schedule(optimizer, epochs: int, warmup: int):
    """最初の数エポックで学習率を上げ、その後コサインで下げる。"""
    warmup = min(warmup, epochs - 1)

    def factor(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / (warmup + 1)
        progress = (epoch - warmup) / max(epochs - warmup, 1)
        return FINAL_LR_RATIO + (1 - FINAL_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _run_stage(model, rep, data: Part, val: Part, val_hidden, std_nm, stage: Stage, plan, t: TrainSettings, seed: int,
               history: list[dict], on_epoch, stop_event, epoch_size: int) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=stage.learning_rate, weight_decay=t.weight_decay)
    scheduler = _schedule(optimizer, stage.epochs, t.warmup_epochs)
    gen = torch.Generator().manual_seed(seed + (PRETRAIN_SEED_OFFSET if stage.name == "pretrain" else 0))
    best_score, best_state, best_epoch, waited = math.inf, None, 0, 0
    if history:      # 前の段の重みより悪くなったときに戻せるよう、始める前の成績も候補に入れる（最良エポック 0）
        best_score = float(_validate(model, rep, val, val_hidden, std_nm)[1].mean())
        best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, stage.epochs + 1):
        if stop_event.is_set():
            raise StopRequested()
        started = time.time()
        used_lr = optimizer.param_groups[0]["lr"]
        train_loss, grad_norm = _train_epoch(model, rep, data, stage, plan, t, optimizer, gen, epoch_size)
        scheduler.step()
        val_loss, val_rmse = _validate(model, rep, val, val_hidden, std_nm)
        score = float(val_rmse.mean())
        if score < best_score - MIN_IMPROVEMENT_NM:
            best_score, best_epoch, waited = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
        record = {"stage": stage.name, "epoch": len(history) + 1, "stage_epoch": epoch, "stage_epochs": stage.epochs,
                  "train_loss": train_loss, "val_loss": val_loss, "val_rmse_x_nm": float(val_rmse[0]),
                  "val_rmse_y_nm": float(val_rmse[1]), "lr": used_lr, "grad_norm": grad_norm,
                  "seconds": round(time.time() - started, 3), "best_epoch": best_epoch}
        history.append(record)
        on_epoch(record)
        if stage.patience is not None and waited >= stage.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)


def _epoch_order(count: int, epoch_size: int, gen) -> torch.Tensor:
    """1エポックで使う Wafer の順。Wafer を減らした学習でも更新回数が変わらないよう、epoch_size 枚ぶん繰り返す。"""
    rounds = math.ceil(epoch_size / count)
    return torch.cat([torch.randperm(count, generator=gen) for _ in range(rounds)])[:epoch_size]


def _train_epoch(model, rep, data: Part, stage: Stage, plan, t: TrainSettings, optimizer, gen, epoch_size) -> tuple[float, float]:
    model.train()
    order = _epoch_order(len(data), epoch_size, gen)
    total, grad_norm = 0.0, 0.0
    low, high = stage.ratio_range
    for start in range(0, len(order), t.batch_size):
        batch = mix_wafers(data.take(order[start:start + t.batch_size]), data, t.mix_strength, gen)
        ratio = low + (high - low) * float(torch.rand(1, generator=gen))
        hidden = make_hidden(batch.valid, stage.mask_mode, ratio, gen, plan)      # 毎回違う位置を隠す（計測計画は固定）
        loss = masked_mse(forward(model, rep, batch, hidden), batch.values, hidden)
        optimizer.zero_grad()
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM))
        optimizer.step()
        total += loss.item() * len(batch)
    return total / len(order), grad_norm


def _validate(model, rep, val: Part, val_hidden, std_nm) -> tuple[float, np.ndarray]:
    """検証は、回帰で使う隠し方（主な比較の割合）に固定する。事前学習中も同じ物差しで推移を見る。"""
    model.eval()
    std = torch.tensor(std_nm, dtype=torch.float32)
    losses, squared, count = [], np.zeros(2), np.zeros(2)
    with torch.no_grad():
        for hidden in val_hidden:
            pred = forward_in_batches(model, rep, val, hidden)
            losses.append(masked_mse(pred, val.values, hidden).item())
            squared += ((((pred - val.values) * std) ** 2) * hidden).sum(dim=(0, 1, 2)).numpy()
            count += hidden.sum(dim=(0, 1, 2)).numpy()
    return float(np.mean(losses)), np.sqrt(squared / np.maximum(count, 1))


def predict(model, rep: Representation, part: Part, hidden: torch.Tensor) -> np.ndarray:
    """全位置の予測値（正規化単位）[W,S,M,2]。"""
    model.eval()
    with torch.no_grad():
        return forward_in_batches(model, rep, part, hidden).numpy()
