"""比較の実行：分割 → 正規化 → ガウス過程回帰（基準）→ 条件ごとの学習 → 隠した点での評価。

条件 = 入力パターン × モデル × 学習の進め方 × 隠し方 × スキャン方向の有無。
テストでは、すべての手法で同じ Wafer・同じ隠し方（同じ乱数）を使う。
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import torch

from . import evaluation, gpr_baseline
from .config import (
    GPR_BENCHMARK, GPR_VARIANTS, MASK_MODES, MODEL_SHORT_NAMES, REGIMES, REPRESENTATIONS, STANDARD_REPRESENTATION,
    ExperimentSettings,
)
from .models import build_model, count_parameters
from .preprocess import WaferDataset
from .representation import Representation, SamplingPlan, make_hidden, make_sampling_plan
from .split import split_wafers
from .training import Part, StopRequested, predict, stages_for, train_model

VAL_REPEATS = 2
TEST_SEED_OFFSET = 10_000
VAL_SEED_OFFSET = 20_000
RATIO_SEED_STEP = 100       # 隠す割合ごとに違う乱数を使う
SHORT_REPRESENTATIONS = {"mark": "①", "shot6": "②", "shotch": "③"}

__all__ = ["StopRequested", "run_experiment", "all_conditions", "Condition", "ExperimentResult"]


@dataclass
class Normalizer:
    mean: np.ndarray   # [2]
    std: np.ndarray    # [2]

    @classmethod
    def fit(cls, values: np.ndarray) -> "Normalizer":
        flat = values.reshape(-1, 2)
        std = np.nanstd(flat, axis=0)
        return cls(np.nanmean(flat, axis=0), np.where(std > 0, std, 1.0))

    def to_part(self, data: WaferDataset) -> Part:
        valid = ~np.isnan(data.values)
        norm = np.where(valid, (data.values - self.mean) / self.std, 0.0)
        return Part(torch.tensor(norm, dtype=torch.float32), torch.tensor(valid),
                    torch.tensor(data.direction, dtype=torch.float32))

    def denorm(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


@dataclass(frozen=True)
class Condition:
    representation: str
    model: str
    mask_mode: str
    use_scan: bool
    regime: str = "pretrain"

    @property
    def key(self) -> str:
        return "|".join([self.representation, self.model, self.mask_mode, "scan" if self.use_scan else "noscan", self.regime])

    @property
    def label(self) -> str:
        """グラフで読めるよう短くする。詳しい条件は表の列に分けて出す。"""
        parts = [SHORT_REPRESENTATIONS[self.representation]]
        parts += [] if self.use_scan else ["Scan方向なし"]
        parts += ["事前学習なし"] if self.regime == "scratch" else []
        return f"{MODEL_SHORT_NAMES[self.model]}（{'・'.join(parts)}）"


@dataclass
class ExperimentResult:
    settings: dict
    split: dict[str, list[str]]
    normalizer: dict
    conditions: list[dict] = field(default_factory=list)        # 学習1回ごとの履歴・収束の判定
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    per_wafer: pd.DataFrame = field(default_factory=pd.DataFrame)
    by_radius: pd.DataFrame = field(default_factory=pd.DataFrame)
    sweep: pd.DataFrame = field(default_factory=pd.DataFrame)    # 計測点数（隠す割合）ごとの誤差
    gpr_fits: pd.DataFrame = field(default_factory=pd.DataFrame)
    points: pd.DataFrame = field(default_factory=pd.DataFrame)   # 主な割合で隠した点の真値と推定値
    maps: dict = field(default_factory=dict)                     # Wafer Map 表示用（最初の隠し方・最初の種）


ProgressFn = Callable[[dict], None]


def all_conditions(settings: ExperimentSettings) -> list[Condition]:
    out = []
    for mask, model, regime, rep, scan in itertools.product(settings.mask_modes, settings.models, settings.regimes,
                                                            settings.representations, settings.scan_options):
        rep = STANDARD_REPRESENTATION[model] if rep == "auto" else rep
        out.append(Condition(rep, model, mask, scan, regime))
    return list(dict.fromkeys(out))      # 「標準」と同じ入力を重ねて選んだときは1回だけ学習する


def fixed_hidden(valid: torch.Tensor, mode: str, ratio: float, repeats: int, seed: int, plan: SamplingPlan) -> list[torch.Tensor]:
    """評価用の固定した隠し方。計測計画は毎回同じ位置になるので1通りだけ。"""
    return [make_hidden(valid, mode, ratio, torch.Generator().manual_seed(seed + r), plan)
            for r in range(1 if mode == "plan" else repeats)]


class _Collector:
    """手法ごとの推定値を受け取り、結果の表にまとめる。"""

    def __init__(self, result: ExperimentResult, part: WaferDataset, hidden: dict, main_ratio: float):
        self.result, self.part, self.hidden, self.main_ratio = result, part, hidden, main_ratio
        self.summary, self.per_wafer, self.by_radius, self.sweep, self.points = [], [], [], [], []

    def add(self, key: str, label: str, mask_mode: str, predictions: list[dict[float, list[np.ndarray]]],
            seeds: list[int], extra: dict) -> dict:
        """predictions[種の番号][割合][隠し方の番号] = 推定値 [W,S,M,2] nm。"""
        for ratio, hiddens in self.hidden[mask_mode].items():
            points = pd.concat([
                evaluation.point_frame(key, seed, r, self.part, pred, hidden.numpy())
                for seed, by_ratio in zip(seeds, predictions)
                for r, (pred, hidden) in enumerate(zip(by_ratio[ratio], hiddens))], ignore_index=True)
            visible = np.mean([(self.part.valid & ~h.numpy()).any(axis=(2, 3)).sum(axis=1).mean() for h in hiddens])
            metrics = evaluation.error_metrics(points)
            self.sweep.append({"condition": key, "label": label, "mask_mode": mask_mode, "hidden_ratio": ratio,
                               "visible_shots": round(float(visible), 1),
                               **{k: metrics[k] for k in ("rmse_x_nm", "rmse_y_nm", "rmse_mean_nm", "rmse_seed_sd_nm")}})
            if ratio != self.main_ratio:
                continue
            per_wafer = evaluation.wafer_rmse(key, points)
            self.per_wafer.append(per_wafer)
            self.by_radius += evaluation.radius_rmse(key, points)
            self.points.append(points)
            self.result.maps[key] = {"pred": np.round(predictions[0][ratio][0], 3), "hidden": hiddens[0].numpy()}
            benchmark = f"{GPR_BENCHMARK}|{mask_mode}"
            row = {"condition": key, "label": label, "mask_mode": mask_mode, **extra,
                   "visible_shots": round(float(visible), 1), **metrics,
                   **evaluation.compare_with_benchmark(pd.concat(self.per_wafer), key, benchmark)}
            self.summary.append(row)
        return row

    def finish(self) -> None:
        r = self.result
        r.summary, r.sweep, r.by_radius = map(pd.DataFrame, (self.summary, self.sweep, self.by_radius))
        r.per_wafer = pd.concat(self.per_wafer, ignore_index=True)
        r.points = pd.concat(self.points, ignore_index=True)


def run_experiment(dataset: WaferDataset, settings: ExperimentSettings, progress: ProgressFn,
                   stop_event: threading.Event | None = None) -> ExperimentResult:
    settings.validate()
    t = settings.train
    stop_event = stop_event or threading.Event()
    ratios, main_ratio = settings.all_ratios(), round(float(t.mask_ratio), 4)
    plan = make_sampling_plan(dataset.shot_xy, dataset.shot_no, t.plan_shots)

    split = split_wafers(dataset.wafers, settings.split)
    parts = {name: dataset.subset(idx) for name, idx in split.items()}
    normalizer = Normalizer.fit(parts["train"].values)
    tensors = {name: normalizer.to_part(part) for name, part in parts.items()}

    result = ExperimentResult(
        settings=settings.to_dict(),
        split={k: parts[k].wafers["Wafer"].tolist() for k in parts},
        normalizer={"mean_nm": normalizer.mean.tolist(), "std_nm": normalizer.std.tolist()},
    )
    test_hidden, val_hidden = {}, {}
    for mode in settings.mask_modes:
        # 計測計画を shotNo で直接指定したときは、隠す割合を変えられない
        mode_ratios = [main_ratio] if mode == "plan" and plan.fixed is not None else ratios
        test_hidden[mode] = {r: fixed_hidden(tensors["test"].valid, mode, r, t.eval_repeats,
                                             t.seed + TEST_SEED_OFFSET + RATIO_SEED_STEP * i, plan)
                             for i, r in enumerate(mode_ratios)}
        val_hidden[mode] = fixed_hidden(tensors["val"].valid, mode, main_ratio, VAL_REPEATS, t.seed + VAL_SEED_OFFSET, plan)

    conditions = all_conditions(settings)
    # 基準を最初に計算する（ほかの手法を基準と比べるため）
    variants = sorted(settings.gpr.variants, key=lambda v: v != GPR_BENCHMARK)
    n_runs = len(settings.mask_modes) * len(variants) + len(conditions) * t.n_seeds
    progress({"type": "start", "n_conditions": n_runs, "split": result.split, "normalizer": result.normalizer})
    collector = _Collector(result, parts["test"], test_hidden, main_ratio)

    _run_gpr(parts, settings, variants, test_hidden, collector, result, progress, stop_event)
    for cond in conditions:
        _run_condition(cond, dataset, settings, ratios, tensors, test_hidden[cond.mask_mode], val_hidden[cond.mask_mode],
                       normalizer, plan, collector, result, progress, stop_event)
    collector.finish()
    return result


def _run_gpr(parts, settings: ExperimentSettings, variants, test_hidden, collector: _Collector, result: ExperimentResult,
             progress: ProgressFn, stop_event: threading.Event) -> None:
    test = parts["test"]
    fits = []
    for mode, variant in itertools.product(settings.mask_modes, variants):
        key, label = f"{variant}|{mode}", GPR_VARIANTS[variant]
        progress({"type": "condition_start", "key": key, "label": f"{label}｜{MASK_MODES[mode]}", "parameters": None,
                  "kind": "gpr"})
        started, done = time.time(), 0
        total = len(test.wafers) * sum(len(h) for h in test_hidden[mode].values())

        def on_wafer():
            nonlocal done
            done += 1
            if stop_event.is_set():
                raise StopRequested()
            progress({"type": "gpr_progress", "key": key, "done": done, "total": total})

        offset = (gpr_baseline.training_mean(parts["train"].values, parts["train"].direction)
                  if variant == "gpr_interaction_mean" else 0.0)
        by_ratio, records = {}, []
        for ratio, hiddens in test_hidden[mode].items():
            by_ratio[ratio] = []
            for repeat, hidden in enumerate(hiddens):
                pred, fit = gpr_baseline.predict_wafers(test.values - offset, hidden.numpy(), test.mark_xy, test.direction,
                                                        settings.gpr, variant != "gpr_additive", on_wafer)
                by_ratio[ratio].append(pred + offset)
                records += [{"condition": key, "hidden_ratio": ratio, "repeat": repeat, **f} for f in fit]
        fits += records
        seconds = round(time.time() - started, 1)
        judged = evaluation.gpr_convergence(records)
        metrics = collector.add(key, label, mode, [by_ratio], [0], {
            "kind": "gpr", "model": variant, "representation": "-", "regime": "-", "use_scan": True, "parameters": None,
            "convergence": judged["status"], "train_seconds": seconds})
        progress({"type": "condition_end", "key": key, "metrics": metrics, "convergence": judged, "seconds": seconds})
    result.gpr_fits = pd.DataFrame(fits)
    if fits:
        names = test.wafers["Wafer"].to_numpy()
        result.gpr_fits.insert(3, "Wafer", names[result.gpr_fits.pop("wafer_index").to_numpy()])


def _run_condition(cond: Condition, dataset: WaferDataset, settings: ExperimentSettings, ratios, tensors, test_hidden,
                   val_hidden, normalizer: Normalizer, plan: SamplingPlan, collector: _Collector,
                   result: ExperimentResult, progress: ProgressFn, stop_event: threading.Event) -> None:
    t = settings.train
    seeds = [t.seed + i for i in range(t.n_seeds)]
    predictions, judgements, total_seconds, parameters = [], [], 0.0, 0
    for seed in seeds:
        if stop_event.is_set():
            raise StopRequested()
        rep = Representation(cond.representation, dataset.shot_xy, dataset.mark_uv, cond.use_scan)
        torch.manual_seed(seed)
        model = build_model(cond.model, rep.in_features, rep.out_features, rep.geometry, t)
        parameters = count_parameters(model)
        run_key = cond.key if len(seeds) == 1 else f"{cond.key}#{seed}"
        run_label = f"{cond.label}｜{MASK_MODES[cond.mask_mode]}" + ("" if len(seeds) == 1 else f"｜乱数の種 {seed}")
        stages = stages_for(cond.regime, cond.mask_mode, ratios, t)
        progress({"type": "condition_start", "key": run_key, "label": run_label, "parameters": parameters, "kind": "nn",
                  "max_epochs": sum(s.epochs for s in stages),
                  "pretrain_epochs": stages[0].epochs if cond.regime == "pretrain" else 0})
        started = time.time()
        history = train_model(model, rep, tensors["train"], tensors["val"], val_hidden, normalizer.std, stages, plan, t,
                              seed, lambda rec: progress({"type": "epoch", "key": run_key, **rec}), stop_event)
        seconds = round(time.time() - started, 1)
        total_seconds += seconds
        predictions.append({r: [normalizer.denorm(predict(model, rep, tensors["test"], h)) for h in hiddens]
                            for r, hiddens in test_hidden.items()})
        judged = evaluation.convergence(history, t.patience)
        judgements.append(judged)
        result.conditions.append({"key": run_key, "condition": cond.key, "label": run_label, "seed": seed,
                                  "parameters": parameters, "train_seconds": seconds, "convergence": judged,
                                  "representation_label": REPRESENTATIONS[cond.representation],
                                  "regime_label": REGIMES[cond.regime], "history": history})
        progress({"type": "condition_end", "key": run_key, "metrics": None, "convergence": judged, "seconds": seconds})
    worst = min((j["status"] for j in judgements), key=["未収束", "ほぼ収束", "収束"].index)
    collector.add(cond.key, cond.label, cond.mask_mode, predictions, seeds, {
        "kind": "nn", "model": cond.model, "representation": cond.representation, "regime": cond.regime,
        "use_scan": cond.use_scan, "parameters": parameters,
        "convergence": worst,
        "train_seconds": round(total_seconds, 1)})
