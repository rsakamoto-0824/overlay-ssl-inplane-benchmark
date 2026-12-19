"""比較の結果一式を1つのファイル（app_result.npz）に保存し、あとで画面に開き直せるようにする。

開いたときに任意のプログラムが動かないよう pickle は使わず、数値の配列と JSON だけで保存する。
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .experiment import ExperimentResult
from .preprocess import WaferDataset

FILE_NAME = "app_result.npz"
FORMAT_VERSION = 1
RESULT_FRAMES = ("summary", "per_wafer", "by_radius", "sweep", "gpr_fits", "points", "ensemble_weights", "curve", "curve_trend",
                 "normalization_trend")
DATASET_FRAMES = ("wafers", "outliers")
DATASET_ARRAYS = ("shot_xy", "mark_uv", "shot_no", "direction", "values")


def _pack_frame(frame: pd.DataFrame) -> str:
    """小数を丸めずに残すため、pandas の to_json ではなく列ごとのリストを JSON にする（NaN はそのまま）。"""
    dates = [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
    columns = {c: (frame[c].astype(str) if c in dates else frame[c]).tolist() for c in frame.columns}
    return json.dumps({"columns": columns, "dates": dates}, ensure_ascii=False)


def _unpack_frame(text: str) -> pd.DataFrame:
    packed = json.loads(text)
    frame = pd.DataFrame(packed["columns"])
    for column in packed["dates"]:
        frame[column] = pd.to_datetime(frame[column].replace("NaT", None))
    return frame


def save(path: Path, result: ExperimentResult, dataset: WaferDataset, info: dict, to_json) -> None:
    """info は一覧に出す見出しと学習の履歴。to_json は numpy・日時を JSON の値へ直す関数。"""
    arrays = {f"dataset_{name}": getattr(dataset, name) for name in DATASET_ARRAYS}
    for i, (key, data) in enumerate(result.maps.items()):
        arrays[f"map_{i}_pred"], arrays[f"map_{i}_hidden"] = data["pred"], data["hidden"]
    frames = {name: getattr(result, name) for name in RESULT_FRAMES}
    frames |= {f"dataset_{name}": getattr(dataset, name) for name in DATASET_FRAMES}
    meta = {
        "version": FORMAT_VERSION, "info": info, "map_keys": list(result.maps), "dataset_log": dataset.log,
        **{k: v for k, v in asdict(_without_tables(result)).items() if k in ("settings", "split", "normalizer", "conditions")},
    }
    for name, frame in frames.items():
        arrays[f"frame_{name}"] = np.array(_pack_frame(frame))
    arrays["meta"] = np.array(json.dumps(to_json(meta), ensure_ascii=False))
    np.savez_compressed(path, **arrays)


def _without_tables(result: ExperimentResult) -> ExperimentResult:
    return ExperimentResult(result.settings, result.split, result.normalizer, result.conditions)


def read_info(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["meta"]))["info"]


def load(path: Path) -> tuple[ExperimentResult, WaferDataset, dict]:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if meta.get("version") != FORMAT_VERSION:
            raise ValueError("この結果は別の版のアプリで保存されたため、開けません。")
        frames = {k.removeprefix("frame_"): _unpack_frame(str(data[k])) for k in data.files if k.startswith("frame_")}
        dataset = WaferDataset(**{name: data[f"dataset_{name}"] for name in DATASET_ARRAYS}, log=meta["dataset_log"],
                               **{name: frames[f"dataset_{name}"] for name in DATASET_FRAMES})
        maps = {key: {"pred": data[f"map_{i}_pred"], "hidden": data[f"map_{i}_hidden"]}
                for i, key in enumerate(meta["map_keys"])}
    result = ExperimentResult(**{k: meta[k] for k in ("settings", "split", "normalizer", "conditions")},
                              # アンサンブル・データ量の評価がない頃に保存した結果も開けるようにする
                              **{name: frames[name] for name in RESULT_FRAMES if name in frames}, maps=maps)
    return result, dataset, meta["info"]
