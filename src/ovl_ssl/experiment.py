"""実験の実行：分割 → 正規化 → 条件ごとの自己教師あり学習 → 隠した点での評価。

条件 = 入力パターン × モデル × 隠し方 × スキャン方向の有無。
テストでは、すべての条件で同じ隠し方（同じ乱数）を使い、公平に比べる。
参考として、見えている点に多項式（XY 3次＋Mark番号ごとのOffset）を当てはめる従来法も評価する。
"""

from __future__ import annotations

import copy
import itertools
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import torch

from .config import COORD_SCALE_MM, MASK_MODES, MODELS, REPRESENTATIONS, ExperimentSettings
from .models import build_model, count_parameters
from .preprocess import WaferDataset
from .representation import Representation, make_hidden
from .split import split_wafers

GRAD_CLIP_NORM = 1.0
VAL_REPEATS = 2
BASELINE_NAME = "baseline_poly3"
BASELINE_POLY_ORDER = 3
BASELINE_RIDGE = 1e-6
TEST_SEED_OFFSET = 10_000
VAL_SEED_OFFSET = 20_000


class StopRequested(Exception):
    """画面の「中止」で学習を止める。"""


@dataclass
class Normalizer:
    mean: np.ndarray   # [2]
    std: np.ndarray    # [2]

    @classmethod
    def fit(cls, values: np.ndarray) -> "Normalizer":
        flat = values.reshape(-1, 2)
        mean = np.nanmean(flat, axis=0)
        std = np.nanstd(flat, axis=0)
        std = np.where(std > 0, std, 1.0)
        return cls(mean, std)

    def to_tensor(self, values: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        valid = ~np.isnan(values)
        norm = np.where(valid, (values - self.mean) / self.std, 0.0)
        return torch.tensor(norm, dtype=torch.float32), torch.tensor(valid)

    def denorm(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


@dataclass
class Condition:
    representation: str
    model: str
    mask_mode: str
    use_scan: bool

    @property
    def key(self) -> str:
        return f"{self.representation}|{self.model}|{self.mask_mode}|{'scan' if self.use_scan else 'noscan'}"

    @property
    def label(self) -> str:
        scan = "＋スキャン方向" if self.use_scan else ""
        return f"{REPRESENTATIONS[self.representation]}{scan} / {MODELS[self.model]} / {MASK_MODES[self.mask_mode]}"


@dataclass
class ExperimentResult:
    settings: dict
    split: dict[str, list[str]]
    normalizer: dict
    conditions: list[dict] = field(default_factory=list)       # 学習履歴と指標
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    per_wafer: pd.DataFrame = field(default_factory=pd.DataFrame)
    points: pd.DataFrame = field(default_factory=pd.DataFrame)  # テストで隠した点の真値と予測
    maps: dict = field(default_factory=dict)                     # Wafer Map 表示用（repeat 0）


ProgressFn = Callable[[dict], None]


def all_conditions(settings: ExperimentSettings) -> list[Condition]:
    return [Condition(r, m, k, s) for r, m, k, s in itertools.product(
        settings.representations, settings.models, settings.mask_modes, settings.scan_options)]


def fixed_hidden(valid: torch.Tensor, mode: str, ratio: float, repeats: int, seed: int) -> list[torch.Tensor]:
    out = []
    for r in range(repeats):
        gen = torch.Generator().manual_seed(seed + r)
        out.append(make_hidden(valid, mode, ratio, gen))
    return out


def run_experiment(dataset: WaferDataset, settings: ExperimentSettings, progress: ProgressFn,
                   stop_event: threading.Event | None = None) -> ExperimentResult:
    settings.validate()
    t = settings.train
    torch.manual_seed(t.seed)
    stop_event = stop_event or threading.Event()

    split = split_wafers(dataset.wafers, settings.split)
    parts = {name: dataset.subset(idx) for name, idx in split.items()}
    normalizer = Normalizer.fit(parts["train"].values)
    tensors = {}
    for name, part in parts.items():
        vals, valid = normalizer.to_tensor(part.values)
        tensors[name] = (vals, valid, torch.tensor(part.direction, dtype=torch.float32))

    result = ExperimentResult(
        settings=settings.to_dict(),
        split={k: parts[k].wafers["Wafer"].tolist() for k in parts},
        normalizer={"mean_nm": normalizer.mean.tolist(), "std_nm": normalizer.std.tolist()},
    )
    conditions = all_conditions(settings)
    progress({"type": "start", "n_conditions": len(conditions), "split": result.split,
              "normalizer": result.normalizer})

    test_vals, test_valid, test_dir = tensors["test"]
    test_hidden = {m: fixed_hidden(test_valid, m, t.mask_ratio, t.eval_repeats, t.seed + TEST_SEED_OFFSET)
                   for m in settings.mask_modes}
    val_hidden = {m: fixed_hidden(tensors["val"][1], m, t.mask_ratio, VAL_REPEATS, t.seed + VAL_SEED_OFFSET)
                  for m in settings.mask_modes}

    summary_rows, wafer_rows, point_frames = [], [], []
    test_part = parts["test"]

    # 参考の従来法（学習不要）
    for mode in settings.mask_modes:
        preds = [baseline_predict(test_part, normalizer, h) for h in test_hidden[mode]]
        _collect(f"{BASELINE_NAME}|{mode}", f"参考：XY{BASELINE_POLY_ORDER}次多項式＋Mark Offset / {MASK_MODES[mode]}",
                 test_part, preds, test_hidden[mode], summary_rows, wafer_rows, point_frames, result.maps,
                 extra={"representation": "-", "model": BASELINE_NAME, "mask_mode": mode, "use_scan": False,
                        "parameters": 0, "best_epoch": 0, "train_seconds": 0.0})

    for index, cond in enumerate(conditions):
        if stop_event.is_set():
            raise StopRequested()
        rep = Representation(cond.representation, dataset.shot_xy, dataset.mark_uv, cond.use_scan)
        torch.manual_seed(t.seed + index)
        model = build_model(cond.model, rep.in_features, rep.out_features, rep.geometry, t)
        info = {"key": cond.key, "label": cond.label, "index": index, "parameters": count_parameters(model),
                **cond.__dict__}
        progress({"type": "condition_start", **info})
        started = time.time()
        history, best_epoch = train_one(model, rep, tensors, val_hidden[cond.mask_mode], normalizer, cond, t,
                                        lambda rec: progress({"type": "epoch", "key": cond.key, **rec}),
                                        stop_event)
        seconds = time.time() - started
        preds = [predict(model, rep, test_vals, test_valid & ~h, test_dir, normalizer) for h in test_hidden[cond.mask_mode]]
        metrics = _collect(cond.key, cond.label, test_part, preds, test_hidden[cond.mask_mode], summary_rows,
                           wafer_rows, point_frames, result.maps,
                           extra={"representation": cond.representation, "model": cond.model,
                                  "mask_mode": cond.mask_mode, "use_scan": cond.use_scan,
                                  "parameters": info["parameters"], "best_epoch": best_epoch,
                                  "train_seconds": round(seconds, 1)})
        result.conditions.append({**info, "history": history, "best_epoch": best_epoch,
                                  "train_seconds": round(seconds, 1), "metrics": metrics})
        progress({"type": "condition_end", "key": cond.key, "metrics": metrics, "best_epoch": best_epoch})

    result.summary = pd.DataFrame(summary_rows)
    result.per_wafer = pd.DataFrame(wafer_rows)
    result.points = pd.concat(point_frames, ignore_index=True) if point_frames else pd.DataFrame()
    return result


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.float()
    return ((pred - target) ** 2 * w).sum() / w.sum().clamp_min(1.0)


def train_one(model, rep: Representation, tensors: dict, val_hidden: list[torch.Tensor], normalizer: Normalizer,
              cond: Condition, t, on_epoch: Callable[[dict], None], stop_event: threading.Event):
    tr_vals, tr_valid, tr_dir = tensors["train"]
    va_vals, va_valid, va_dir = tensors["val"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t.epochs, eta_min=t.learning_rate * 0.05)
    gen = torch.Generator().manual_seed(t.seed)
    history, best_score, best_state, best_epoch, waited = [], math.inf, None, 0, 0
    n_train = tr_vals.shape[0]

    for epoch in range(1, t.epochs + 1):
        if stop_event.is_set():
            raise StopRequested()
        started = time.time()
        model.train()
        order = torch.randperm(n_train, generator=gen)
        total, count = 0.0, 0
        for start in range(0, n_train, t.batch_size):
            idx = order[start:start + t.batch_size]
            vals, valid, direction = tr_vals[idx], tr_valid[idx], tr_dir[idx]
            hidden = make_hidden(valid, cond.mask_mode, t.mask_ratio, gen)   # 毎回違う位置を隠す
            pred = rep.decode(model(rep.encode(vals, valid & ~hidden, direction)))
            loss = masked_mse(pred, vals, hidden)
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            total += loss.item() * len(idx)
            count += len(idx)
        scheduler.step()

        model.eval()
        val_losses, sq, n = [], np.zeros(2), np.zeros(2)
        with torch.no_grad():
            for hidden in val_hidden:
                pred = rep.decode(model(rep.encode(va_vals, va_valid & ~hidden, va_dir)))
                val_losses.append(masked_mse(pred, va_vals, hidden).item())
                err = ((pred - va_vals) * torch.tensor(normalizer.std, dtype=torch.float32)) ** 2
                sq += (err * hidden).sum(dim=(0, 1, 2)).numpy()
                n += hidden.sum(dim=(0, 1, 2)).numpy()
        rmse = np.sqrt(sq / np.maximum(n, 1))
        score = float(rmse.mean())
        improved = score < best_score - 1e-6
        if improved:
            best_score, best_epoch, waited = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
        record = {"epoch": epoch, "train_loss": total / max(count, 1), "val_loss": float(np.mean(val_losses)),
                  "val_rmse_x_nm": float(rmse[0]), "val_rmse_y_nm": float(rmse[1]),
                  "lr": optimizer.param_groups[0]["lr"], "grad_norm": float(grad_norm),
                  "seconds": round(time.time() - started, 3), "best_epoch": best_epoch,
                  "max_epochs": t.epochs}
        history.append(record)
        on_epoch(record)
        if waited >= t.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_epoch


def predict(model, rep: Representation, vals, visible, direction, normalizer: Normalizer) -> np.ndarray:
    """全位置の予測値（nm）[W,S,M,2]。"""
    model.eval()
    with torch.no_grad():
        pred = rep.decode(model(rep.encode(vals, visible, direction))).numpy()
    return normalizer.denorm(pred)


def baseline_predict(part: WaferDataset, normalizer: Normalizer, hidden: torch.Tensor) -> np.ndarray:
    """見えている点に XY 3次多項式＋Mark番号ごとの Offset を最小二乗で当てはめる。"""
    xy = part.mark_xy / COORD_SCALE_MM                                     # [S,M,2]
    x, y = xy[..., 0].reshape(-1), xy[..., 1].reshape(-1)
    terms = [x ** i * y ** j for i in range(BASELINE_POLY_ORDER + 1)
             for j in range(BASELINE_POLY_ORDER + 1 - i)]
    n_s, n_m = part.mark_xy.shape[:2]
    mark_id = np.tile(np.arange(n_m), n_s)
    for m in range(1, n_m):
        terms.append((mark_id == m).astype(float))
    design = np.stack(terms, axis=1)                               # [S*M, P]
    out = np.zeros_like(part.values)
    hidden_np = hidden.numpy()
    for w in range(part.values.shape[0]):
        for axis in range(2):
            v = part.values[w, :, :, axis].reshape(-1)
            use = ~np.isnan(v) & ~hidden_np[w, :, :, axis].reshape(-1)
            a = design[use]
            coef = np.linalg.solve(a.T @ a + BASELINE_RIDGE * np.eye(a.shape[1]), a.T @ v[use])
            out[w, :, :, axis] = (design @ coef).reshape(n_s, n_m)
    return out


def _collect(key, label, part: WaferDataset, preds, hiddens, summary_rows, wafer_rows, point_frames, maps,
             extra: dict) -> dict:
    """隠した点で誤差を集計する（X・Y 別）。"""
    truth = part.values
    frames = []
    s_idx, m_idx = np.meshgrid(np.arange(truth.shape[1]), np.arange(truth.shape[2]), indexing="ij")
    for r, (pred, hidden) in enumerate(zip(preds, hiddens)):
        h = hidden.numpy()
        for axis, name in enumerate("XY"):
            w_i, s_i, m_i = np.nonzero(h[..., axis])
            frames.append(pd.DataFrame({
                "condition": key, "repeat": r, "Wafer": part.wafers["Wafer"].to_numpy()[w_i],
                "shotNo": part.shot_no[s_i], "markIndex": m_i + 1, "axis": name,
                "x_mm": part.mark_xy[s_i, m_i, 0], "y_mm": part.mark_xy[s_i, m_i, 1],
                "true_nm": truth[w_i, s_i, m_i, axis], "pred_nm": pred[w_i, s_i, m_i, axis],
            }))
    points = pd.concat(frames, ignore_index=True)
    points["error_nm"] = points["pred_nm"] - points["true_nm"]
    point_frames.append(points)

    metrics = {"condition": key, "label": label, **extra}
    for name in "XY":
        p = points[points["axis"] == name]
        err = p["error_nm"].to_numpy()
        sst = ((p["true_nm"] - p["true_nm"].mean()) ** 2).sum()
        metrics[f"rmse_{name.lower()}_nm"] = float(np.sqrt(np.mean(err ** 2)))
        metrics[f"mae_{name.lower()}_nm"] = float(np.mean(np.abs(err)))
        metrics[f"r2_{name.lower()}"] = float(1 - (err ** 2).sum() / sst) if sst > 0 else float("nan")
        metrics[f"n_{name.lower()}"] = int(len(err))
    metrics["rmse_mean_nm"] = (metrics["rmse_x_nm"] + metrics["rmse_y_nm"]) / 2
    summary_rows.append(metrics)

    per = (points.groupby(["Wafer", "axis"])["error_nm"].apply(lambda e: float(np.sqrt(np.mean(e ** 2))))
                 .unstack("axis"))
    for wafer, row in per.iterrows():
        wafer_rows.append({"condition": key, "Wafer": wafer, "rmse_x_nm": row.get("X", np.nan),
                           "rmse_y_nm": row.get("Y", np.nan)})

    # Wafer Map 用（最初の隠し方）。NaN は JSON で null にする
    maps[key] = {"pred": np.round(preds[0], 3), "hidden": hiddens[0].numpy()}
    return metrics
