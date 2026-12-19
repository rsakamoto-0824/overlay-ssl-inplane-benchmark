"""比較の実行：分割 → 正規化 → ガウス過程回帰（基準）→ 条件ごとの学習 → アンサンブル → データ量を変えた学習。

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

from . import ensemble, evaluation, gpr_baseline, learning_curve
from .config import (
    ENSEMBLE_GPR_MEMBERS, ENSEMBLES, GPR_BENCHMARK, GPR_VARIANTS, MASK_MODES, MODEL_SHORT_NAMES, NORMALIZATION_SHORT_NAMES,
    REGIMES, REPRESENTATIONS, STANDARD_REPRESENTATION, ExperimentSettings,
)
from .models import build_model, count_parameters
from .preprocess import WaferDataset
from .representation import Representation, SamplingPlan, make_hidden, make_sampling_plan
from .split import split_wafers
from .training import Part, StopRequested, pick_device, predict, stages_for, train_model

VAL_REPEATS = 2
TEST_SEED_OFFSET = 10_000
VAL_SEED_OFFSET = 20_000
ENSEMBLE_SEED_OFFSET = 40_000   # 重みを決める隠し方は、最良のエポックを選ぶ隠し方と別にする
RATIO_SEED_STEP = 100       # 隠す割合ごとに違う乱数を使う
GPR_MEAN = "gpr_interaction_mean"
STANDARD_NORMALIZATION = "global"
MIN_WAFERS_FOR_POSITION_STD = 10    # 位置ごとの標準偏差は、これより少ない枚数では不安定なので全体の値を使う
SHORT_REPRESENTATIONS = {"mark": "①", "shot6": "②", "shotch": "③"}

__all__ = ["StopRequested", "run_experiment", "all_conditions", "Condition", "ExperimentResult"]


@dataclass
class Normalizer:
    """学習 Wafer だけから決める標準化。平均と標準偏差は、全体なら [2]、位置ごとなら [S,M,2]。"""

    mean: np.ndarray
    std: np.ndarray
    per_wafer: bool = False

    @classmethod
    def fit(cls, values: np.ndarray, kind: str = STANDARD_NORMALIZATION) -> "Normalizer":
        by_position = kind in ("position_mean", "position")
        mean = gpr_baseline.training_mean(values) if by_position else np.nanmean(values.reshape(-1, 2), axis=0)
        residual = values - mean
        std = np.nanstd(residual.reshape(-1, 2), axis=0)
        std = np.where(std > 0, std, 1.0)
        if kind == "position":
            count = (~np.isnan(values)).sum(axis=0)
            each = np.sqrt(np.nansum(residual ** 2, axis=0) / np.maximum(count, 1))
            std = np.where((count >= MIN_WAFERS_FOR_POSITION_STD) & (each > 0), each, std)
        return cls(mean, std, kind == "wafer")

    def to_part(self, data: WaferDataset) -> Part:
        valid = ~np.isnan(data.values)
        norm = np.where(valid, (data.values - self.mean) / self.std, 0.0)
        return Part(torch.tensor(norm, dtype=torch.float32), torch.tensor(valid),
                    torch.tensor(data.direction, dtype=torch.float32), self.per_wafer)

    def denorm(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


@dataclass(frozen=True)
class Condition:
    representation: str
    model: str
    mask_mode: str
    use_scan: bool
    regime: str = "pretrain"
    normalization: str = STANDARD_NORMALIZATION

    @property
    def base_key(self) -> str:
        """標準化の方法を除いたキー。"""
        return "|".join([self.representation, self.model, self.mask_mode, "scan" if self.use_scan else "noscan", self.regime])

    @property
    def key(self) -> str:
        return self.base_key + _normalization_tag(self.normalization)

    @property
    def label(self) -> str:
        """グラフで読めるよう短くする。詳しい条件は表の列に分けて出す。"""
        return f"{MODEL_SHORT_NAMES[self.model]}（{'・'.join([SHORT_REPRESENTATIONS[self.representation], *self.notes])}）"

    @property
    def notes(self) -> list[str]:
        """標準と違うところだけを名前に出す。"""
        return ([] if self.use_scan else ["Scan方向なし"]) + (["事前学習なし"] if self.regime == "scratch" else []) + (
            [NORMALIZATION_SHORT_NAMES[self.normalization]] if self.normalization != STANDARD_NORMALIZATION else [])


def _normalization_tag(normalization: str) -> str:
    return "" if normalization == STANDARD_NORMALIZATION else f"|{normalization}"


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
    ensemble_weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    curve: pd.DataFrame = field(default_factory=pd.DataFrame)          # 学習 Wafer の枚数ごとの誤差
    curve_trend: pd.DataFrame = field(default_factory=pd.DataFrame)    # 枚数を増やした効果のまとめ
    normalization_trend: pd.DataFrame = field(default_factory=pd.DataFrame)     # 標準化の方法どうしの比較
    maps: dict = field(default_factory=dict)                     # Wafer Map 表示用（最初の隠し方・最初の種）


ProgressFn = Callable[[dict], None]
Predictions = dict[float, list[np.ndarray]]     # [割合][隠し方の番号] = 推定値 [W,S,M,2] nm


def all_conditions(settings: ExperimentSettings) -> list[Condition]:
    out = []
    for mask, norm, model, regime, rep, scan in itertools.product(
            settings.mask_modes, settings.normalizations, settings.models, settings.regimes, settings.representations,
            settings.scan_options):
        rep = STANDARD_REPRESENTATION[model] if rep == "auto" else rep
        out.append(Condition(rep, model, mask, scan, regime, norm))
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
        self.curve, self.curve_wafers = [], []

    def _points(self, key: str, mask_mode: str, ratio: float, predictions: list[Predictions], seeds: list[int]) -> pd.DataFrame:
        return pd.concat([
            evaluation.point_frame(key, seed, r, self.part, pred, hidden.numpy())
            for seed, by_ratio in zip(seeds, predictions)
            for r, (pred, hidden) in enumerate(zip(by_ratio[ratio], self.hidden[mask_mode][ratio]))], ignore_index=True)

    def add(self, key: str, label: str, mask_mode: str, predictions: list[Predictions],
            seeds: list[int], extra: dict) -> dict:
        """predictions は乱数の種ごと。"""
        for ratio, hiddens in self.hidden[mask_mode].items():
            points = self._points(key, mask_mode, ratio, predictions, seeds)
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

    def add_curve(self, key: str, label: str, mask_mode: str, train_wafers: int, predictions: list[Predictions],
                  seeds: list[int], normalization: str = "-") -> None:
        """学習 Wafer を減らしたときの誤差。主な割合だけで評価する。"""
        points = self._points(key, mask_mode, self.main_ratio, predictions, seeds)
        per_wafer = evaluation.wafer_rmse(key, points)
        bench = [p for p in self.per_wafer if p["condition"].iat[0] == f"{GPR_BENCHMARK}|{mask_mode}"]
        compared = evaluation.compare_with_benchmark(pd.concat([*bench, per_wafer]), key, f"{GPR_BENCHMARK}|{mask_mode}")
        self.curve_wafers.append(per_wafer.assign(train_wafers=train_wafers))
        self.curve.append(self._curve_row({**evaluation.error_metrics(points), **compared, "condition": key, "label": label,
                                           "mask_mode": mask_mode, "normalization": normalization}, train_wafers))

    @staticmethod
    def _curve_row(row: dict, train_wafers: int) -> dict:
        names = ("condition", "label", "mask_mode", "normalization", "rmse_x_nm", "rmse_y_nm", "rmse_mean_nm", "rmse_seed_sd_nm",
                 "improvement_pct", "verdict")
        uses_training = not row["condition"].startswith((f"{GPR_BENCHMARK}|", "gpr_additive|"))
        return {**{k: row[k] for k in names}, "train_wafers": train_wafers, "uses_training": uses_training}

    def finish_curve(self, total_wafers: int, counts: list[int]) -> None:
        """主な比較（全部の学習 Wafer）の結果をつなぎ、枚数を増やした効果をまとめる。"""
        studied = {row["condition"] for row in self.curve}
        for row in self.summary:
            if row["condition"] in studied:
                self.curve.append(self._curve_row(row, total_wafers))
            elif row["condition"].startswith(f"{GPR_BENCHMARK}|"):       # 学習データを使わないので、どの枚数でも同じ
                self.curve += [self._curve_row(row, n) for n in [*counts, total_wafers]]
        self.curve_wafers += [p.assign(train_wafers=total_wafers) for p in self.per_wafer if p["condition"].iat[0] in studied]
        self.result.curve = pd.DataFrame(self.curve)
        self.result.curve_trend = learning_curve.trends(self.result.curve, pd.concat(self.curve_wafers, ignore_index=True))

    def compare_normalizations(self) -> None:
        """同じ手法どうしで、標準化の方法による差をテスト Wafer ごとに比べる。"""
        rows = [r for r in self.summary if r["normalization"] != "-"]
        kinds = list(dict.fromkeys(r["normalization"] for r in rows))
        if len(kinds) < 2:
            return
        reference = STANDARD_NORMALIZATION if STANDARD_NORMALIZATION in kinds else kinds[0]
        per_wafer = pd.concat(self.per_wafer)
        table = []
        for row in rows:
            base = next(r for r in rows if r["base_key"] == row["base_key"] and r["normalization"] == reference)
            compared = evaluation.compare_with_benchmark(per_wafer, row["condition"], base["condition"])
            table.append({"base_label": base["label"], "kind": row["kind"], "model": row["model"], "regime": row["regime"],
                          **{k: row[k] for k in ("condition", "base_key", "mask_mode", "normalization", "val_rmse_nm", "rmse_mean_nm")},
                          "reference": reference, "change_pct": -compared["improvement_pct"], "p_value": compared["p_value"],
                          "verdict": {"基準より良い": "改善", "基準より悪い": "悪化"}.get(compared["verdict"], compared["verdict"])})
        self.result.normalization_trend = pd.DataFrame(table)

    def finish(self) -> None:
        r = self.result
        r.summary, r.sweep, r.by_radius = map(pd.DataFrame, (self.summary, self.sweep, self.by_radius))
        r.per_wafer = pd.concat(self.per_wafer, ignore_index=True)
        r.points = pd.concat(self.points, ignore_index=True)


@dataclass
class _Run:
    """1回の比較を通して変わらないもの。"""

    dataset: WaferDataset
    settings: ExperimentSettings
    parts: dict[str, WaferDataset]
    plan: SamplingPlan
    main_ratio: float
    hidden: dict                # [区分][隠し方][割合] = 評価用の隠し方。区分は test と val（アンサンブルの重み用）
    select_hidden: dict         # [隠し方] = 最良のエポックを選ぶための検証の隠し方
    result: ExperimentResult
    collector: _Collector
    progress: ProgressFn
    stop_event: threading.Event

    @property
    def seeds(self) -> list[int]:
        return [self.settings.train.seed + i for i in range(self.settings.train.n_seeds)]

    @property
    def weighs_gpr(self) -> bool:
        return "ens_weighted" in self.settings.ensembles

    def check_stop(self) -> None:
        if self.stop_event.is_set():
            raise StopRequested()


@dataclass
class _TrainData:
    """学習に使う Wafer と、それに合わせた標準化。"""

    part: WaferDataset
    normalizer: Normalizer
    tensors: dict[str, Part]

    @classmethod
    def build(cls, parts: dict[str, WaferDataset], train: WaferDataset, kind: str = STANDARD_NORMALIZATION) -> "_TrainData":
        normalizer = Normalizer.fit(train.values, kind)
        return cls(train, normalizer, {"train": normalizer.to_part(train),
                                       **{k: normalizer.to_part(parts[k]) for k in ("val", "test")}})


def run_experiment(dataset: WaferDataset, settings: ExperimentSettings, progress: ProgressFn,
                   stop_event: threading.Event | None = None) -> ExperimentResult:
    settings.validate()
    t = settings.train
    ratios, main_ratio = settings.all_ratios(), round(float(t.mask_ratio), 4)
    plan = make_sampling_plan(dataset.shot_xy, dataset.shot_no, t.plan_shots)

    split = split_wafers(dataset.wafers, settings.split)
    parts = {name: dataset.subset(idx) for name, idx in split.items()}
    data = _TrainData.build(parts, parts["train"])
    result = ExperimentResult(
        settings=settings.to_dict(),
        split={k: parts[k].wafers["Wafer"].tolist() for k in parts},
        normalizer={"mean_nm": data.normalizer.mean.tolist(), "std_nm": data.normalizer.std.tolist()},
    )
    hidden, select_hidden = {"test": {}, "val": {}}, {}
    for mode in settings.mask_modes:
        # 計測計画を shotNo で直接指定したときは、隠す割合を変えられない
        mode_ratios = [main_ratio] if mode == "plan" and plan.fixed is not None else ratios
        for name, repeats, offset in (("test", t.eval_repeats, TEST_SEED_OFFSET), ("val", VAL_REPEATS, ENSEMBLE_SEED_OFFSET)):
            hidden[name][mode] = {r: fixed_hidden(data.tensors[name].valid, mode, r, repeats,
                                                  t.seed + offset + RATIO_SEED_STEP * i, plan)
                                  for i, r in enumerate(mode_ratios)}
        select_hidden[mode] = fixed_hidden(data.tensors["val"].valid, mode, main_ratio, VAL_REPEATS, t.seed + VAL_SEED_OFFSET, plan)

    conditions = all_conditions(settings)
    counts = learning_curve.sizes(t.curve_counts, len(parts["train"].wafers))
    n_runs = len(settings.mask_modes) * len(settings.gpr.variants) + len(conditions) * t.n_seeds * (1 + len(counts))
    progress({"type": "start", "n_conditions": n_runs, "split": result.split, "normalizer": result.normalizer})
    run = _Run(dataset, settings, parts, plan, main_ratio, hidden, select_hidden, result,
               _Collector(result, parts["test"], hidden["test"], main_ratio), progress, stop_event or threading.Event())

    # 基準を最初に計算する（ほかの手法を基準と比べるため）
    gpr_predictions = _run_gpr(run)
    by_norm = {kind: _TrainData.build(parts, parts["train"], kind) for kind in settings.normalizations}
    nn_predictions = {cond: _run_condition(run, cond, by_norm[cond.normalization]) for cond in conditions}
    _run_ensembles(run, gpr_predictions, nn_predictions)
    if counts:
        _run_curve(run, conditions, counts, gpr_predictions)
    run.collector.compare_normalizations()
    run.collector.finish()
    return result


# ---------- ガウス過程回帰 ----------
def _run_gpr(run: _Run) -> dict:
    """テストの評価を済ませ、アンサンブル用の推定値 [(手法, 隠し方)][区分] を返す。"""
    settings, fits, out = run.settings, [], {}
    variants = sorted(settings.gpr.variants, key=lambda v: v != GPR_BENCHMARK)
    for mode, variant in itertools.product(settings.mask_modes, variants):
        key, label = f"{variant}|{mode}", GPR_VARIANTS[variant]
        run.progress({"type": "condition_start", "key": key, "label": f"{label}｜{MASK_MODES[mode]}", "parameters": None,
                      "kind": "gpr"})
        started, done = time.time(), 0
        names = ["test"] + (["val"] if run.weighs_gpr and variant in ENSEMBLE_GPR_MEMBERS else [])
        total = sum(len(run.parts[n].wafers) * len(h) for n in names for h in run.hidden[n][mode].values())

        def on_wafer():
            nonlocal done
            done += 1
            run.check_stop()
            run.progress({"type": "gpr_progress", "key": key, "done": done, "total": total})

        predictions, records = {}, []
        for name in names:
            predictions[name], fit = _predict_gpr(run, variant, name, run.hidden[name][mode], run.parts["train"], on_wafer)
            records += [{"condition": key, **f} for f in fit] if name == "test" else []
        fits += records
        out[variant, mode] = predictions
        seconds = round(time.time() - started, 1)
        judged = evaluation.gpr_convergence(records)
        metrics = run.collector.add(key, label, mode, [predictions["test"]], [0], {
            "kind": "gpr", "model": variant, "representation": "-", "regime": "-", "use_scan": True, "parameters": None,
            "normalization": "-", "base_key": key, "val_rmse_nm": None, "convergence": judged["status"], "train_seconds": seconds})
        run.progress({"type": "condition_end", "key": key, "metrics": metrics, "convergence": judged, "seconds": seconds})
    run.result.gpr_fits = pd.DataFrame(fits)
    if fits:
        wafers = run.parts["test"].wafers["Wafer"].to_numpy()
        run.result.gpr_fits.insert(3, "Wafer", wafers[run.result.gpr_fits.pop("wafer_index").to_numpy()])
    return out


def _predict_gpr(run: _Run, variant: str, name: str, hidden_by_ratio: dict, train: WaferDataset,
                 on_wafer=None) -> tuple[Predictions, list[dict]]:
    part = run.parts[name]
    offset = gpr_baseline.training_mean(train.values) if variant == GPR_MEAN else 0.0
    predictions, records = {}, []
    for ratio, hiddens in hidden_by_ratio.items():
        predictions[ratio] = []
        for repeat, hidden in enumerate(hiddens):
            pred, fit = gpr_baseline.predict_wafers(part.values - offset, hidden.numpy(), part.mark_xy, part.direction,
                                                    run.settings.gpr, variant != "gpr_additive", on_wafer)
            predictions[ratio].append(pred + offset)
            records += [{"hidden_ratio": ratio, "repeat": repeat, **f} for f in fit]
    return predictions, records


# ---------- 学習する手法 ----------
def _train_once(run: _Run, cond: Condition, seed: int, data: _TrainData, hidden: dict, tag: str = "",
                note: str = "") -> tuple[dict[str, Predictions], dict]:
    """1回学習し、hidden[区分][割合] の隠し方で推定する。学習の記録も返す。"""
    run.check_stop()
    t, dataset = run.settings.train, run.dataset
    rep = Representation(cond.representation, dataset.shot_xy, dataset.mark_uv, cond.use_scan)
    torch.manual_seed(seed)
    model = build_model(cond.model, rep.in_features, rep.out_features, rep.geometry, t).to(pick_device(t.device))
    parameters = count_parameters(model)
    key = cond.key + tag + ("" if t.n_seeds == 1 else f"#{seed}")
    label = f"{cond.label}｜{MASK_MODES[cond.mask_mode]}{note}" + ("" if t.n_seeds == 1 else f"｜乱数の種 {seed}")
    stages = stages_for(cond.regime, cond.mask_mode, run.settings.all_ratios(), t)
    run.progress({"type": "condition_start", "key": key, "label": label, "parameters": parameters, "kind": "nn",
                  "max_epochs": sum(s.epochs for s in stages),
                  "pretrain_epochs": stages[0].epochs if cond.regime == "pretrain" else 0})
    started = time.time()
    history = train_model(model, rep, data.tensors["train"], data.tensors["val"], run.select_hidden[cond.mask_mode],
                          data.normalizer.std, stages, run.plan, t, seed,
                          lambda rec: run.progress({"type": "epoch", "key": key, **rec}), run.stop_event,
                          epoch_size=min(len(run.parts["train"].wafers), t.epoch_wafers))
    seconds = round(time.time() - started, 1)
    predictions = {name: {r: [data.normalizer.denorm(predict(model, rep, data.tensors[name], h)) for h in hiddens]
                          for r, hiddens in by_ratio.items()} for name, by_ratio in hidden.items()}
    judged = evaluation.convergence(history, t.patience)
    record = {"key": key, "condition": cond.key, "label": label, "seed": seed, "train_wafers": len(data.part.wafers),
              "parameters": parameters, "train_seconds": seconds, "convergence": judged,
              # 各段の終わりに最良の重みへ戻すので、最後に使う重みの検証 RMSE は全エポックの最小値と同じ
              "val_rmse_nm": min((h["val_rmse_x_nm"] + h["val_rmse_y_nm"]) / 2 for h in history),
              "representation_label": REPRESENTATIONS[cond.representation], "regime_label": REGIMES[cond.regime], "history": history}
    run.result.conditions.append(record)
    run.progress({"type": "condition_end", "key": key, "metrics": None, "convergence": judged, "seconds": seconds})
    return predictions, record


def _run_condition(run: _Run, cond: Condition, data: _TrainData) -> list[dict[str, Predictions]]:
    """主な比較の学習。乱数の種ごとの推定値 [種][区分] を返す。"""
    hidden = {name: run.hidden[name][cond.mask_mode] for name in ("test", "val")}
    runs = [_train_once(run, cond, seed, data, hidden) for seed in run.seeds]
    records = [record for _, record in runs]
    worst = min((r["convergence"]["status"] for r in records), key=["未収束", "ほぼ収束", "収束"].index)
    run.collector.add(cond.key, cond.label, cond.mask_mode, [p["test"] for p, _ in runs], run.seeds, {
        "kind": "nn", "model": cond.model, "representation": cond.representation, "regime": cond.regime,
        "use_scan": cond.use_scan, "parameters": records[0]["parameters"], "convergence": worst,
        "normalization": cond.normalization, "base_key": cond.base_key,
        "val_rmse_nm": float(np.mean([r["val_rmse_nm"] for r in records])),
        "train_seconds": round(sum(r["train_seconds"] for r in records), 1)})
    return [p for p, _ in runs]


# ---------- アンサンブル ----------
def _ensemble_groups(conditions: list[Condition]) -> list[list[Condition]]:
    """隠し方・学習の進め方・スキャン方向の有無・標準化が同じ条件どうしを1組にする。"""
    groups: dict[tuple, list[Condition]] = {}
    for cond in conditions:
        groups.setdefault((cond.mask_mode, cond.regime, cond.use_scan, cond.normalization), []).append(cond)
    return list(groups.values())


def _ensembles_of(run: _Run, group: list[Condition], gpr: dict, nn: dict, hidden_val: dict):
    """1組ぶんのアンサンブル（手法, キー, 名前, 種ごとのテストの推定値, 重みの表）を順に返す。

    gpr[(手法, 隠し方)][区分]、nn[条件][種の番号][区分] は推定値。
    """
    first = group[0]
    truth = run.parts["val"].values
    for kind in run.settings.ensembles:
        gpr_members = [v for v in ENSEMBLE_GPR_MEMBERS if (v, first.mask_mode) in gpr] if kind == "ens_weighted" else []
        if kind == "ens_nn" and len(group) < 2:         # 1手法だけの平均は元の手法と同じ
            continue
        labels = [GPR_VARIANTS[v] for v in gpr_members] + [c.label for c in group]
        key = "|".join([kind, first.mask_mode, "scan" if first.use_scan else "noscan", first.regime]) + _normalization_tag(first.normalization)
        label = ENSEMBLES[kind] + "".join(f"・{note}" for note in first.notes)
        by_seed, rows = [], []
        for i, seed in enumerate(run.seeds):
            members = [gpr[v, first.mask_mode] for v in gpr_members] + [nn[c][i] for c in group]
            prediction = {}
            for ratio in members[0]["test"]:
                if kind == "ens_nn":
                    weights = np.full(len(members), 1 / len(members))
                else:
                    mask = np.stack([h.numpy() for h in hidden_val[first.mask_mode][ratio]]) & ~np.isnan(truth)
                    weights = ensemble.fit_weights([np.stack(m["val"][ratio]) for m in members],
                                                   np.broadcast_to(truth, mask.shape), mask)
                prediction[ratio] = [ensemble.combine(list(preds), weights) for preds in zip(*(m["test"][ratio] for m in members))]
                rows += [{"condition": key, "label": label, "mask_mode": first.mask_mode, "normalization": first.normalization, "seed": seed, "hidden_ratio": ratio,
                          "member": name, "weight": float(w)} for name, w in zip(labels, weights)]
            by_seed.append(prediction)
        yield kind, key, label, by_seed, rows


def _run_ensembles(run: _Run, gpr: dict, nn: dict) -> None:
    table = []
    for group in _ensemble_groups(list(nn)):
        first = group[0]
        for kind, key, label, by_seed, rows in _ensembles_of(run, group, gpr, nn, run.hidden["val"]):
            table += rows
            run.collector.add(key, label, first.mask_mode, by_seed, run.seeds, {
                "kind": "ensemble", "model": kind, "representation": "-", "regime": first.regime, "use_scan": first.use_scan,
                "normalization": first.normalization, "base_key": key.removesuffix(_normalization_tag(first.normalization)),
                "val_rmse_nm": None, "parameters": None, "convergence": "—", "train_seconds": None})
    run.result.ensemble_weights = pd.DataFrame(table)


# ---------- データ量と誤差 ----------
def _run_curve(run: _Run, conditions: list[Condition], counts: list[int], gpr: dict) -> None:
    train = run.parts["train"]
    only_main = {name: {mode: {run.main_ratio: h[run.main_ratio]} for mode, h in run.hidden[name].items()} for name in ("test", "val")}
    for count in counts:
        smaller = [train.subset(learning_curve.pick_wafers(len(train.wafers), count, seed)) for seed in run.seeds]
        subsets = {kind: [_TrainData.build(run.parts, part, kind) for part in smaller] for kind in run.settings.normalizations}
        nn = {}
        for cond in conditions:
            hidden = {name: only_main[name][cond.mask_mode] for name in only_main}
            nn[cond] = [_train_once(run, cond, seed, data, hidden, f"|n{count}", f"｜学習 {count} 枚")[0]
                        for seed, data in zip(run.seeds, subsets[cond.normalization])]
            run.collector.add_curve(cond.key, cond.label, cond.mask_mode, count, [p["test"] for p in nn[cond]], run.seeds,
                                    cond.normalization)
        gpr_small = dict(gpr)
        for mode in run.settings.mask_modes:
            if (GPR_MEAN, mode) not in gpr:
                continue
            # 平均を引く GPR も学習 Wafer を使うので、減らした Wafer で平均を作り直す（アンサンブルの候補は最初の種で代表する）
            by_seed = [{name: _predict_gpr(run, GPR_MEAN, name, only_main[name][mode], part)[0]
                        for name in (["test", "val"] if run.weighs_gpr else ["test"])} for part in smaller]
            gpr_small[GPR_MEAN, mode] = by_seed[0]
            run.collector.add_curve(f"{GPR_MEAN}|{mode}", GPR_VARIANTS[GPR_MEAN], mode, count, [p["test"] for p in by_seed], run.seeds)
        small = {k: {name: {run.main_ratio: p[run.main_ratio]} for name, p in v.items()} for k, v in gpr_small.items()}
        for group in _ensemble_groups(conditions):
            for _, key, label, by_seed, _ in _ensembles_of(run, group, small, nn, run.hidden["val"]):
                run.collector.add_curve(key, label, group[0].mask_mode, count, by_seed, run.seeds, group[0].normalization)
    run.collector.finish_curve(len(train.wafers), counts)
