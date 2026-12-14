"""データ分割：学習・検証・テストを Wafer 単位／Lot 単位／時系列で分ける。

同じ Wafer の点が学習とテストにまたがらないよう、必ず Wafer 以上の単位で分ける。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SplitSettings

SPLIT_NAMES = ("train", "val", "test")


def split_wafers(wafers: pd.DataFrame, settings: SplitSettings) -> dict[str, np.ndarray]:
    """wafers（Wafer, Lot, DateTime 列）から、各区分の行番号を返す。"""
    n = len(wafers)
    if n < 3:
        raise ValueError(f"Wafer が {n} 枚しかありません。学習・検証・テストに分けるには3枚以上必要です。")

    if settings.unit == "time":
        order = np.argsort(wafers["DateTime"].to_numpy(), kind="stable")   # 古い順に学習→検証→テスト
        groups = [[i] for i in order]
    else:
        key = "Lot" if settings.unit == "lot" else "Wafer"
        labels = wafers[key].to_numpy()
        unique = pd.unique(labels)
        rng = np.random.default_rng(settings.seed)
        unique = unique[rng.permutation(len(unique))]
        groups = [list(np.nonzero(labels == g)[0]) for g in unique]
        if len(groups) < 3:
            raise ValueError(f"{key} が {len(groups)} 種類しかないため3区分に分けられません。分割単位を変えてください。")

    n_groups = len(groups)
    n_train = max(1, int(round(n_groups * settings.train_ratio)))
    n_val = max(1, int(round(n_groups * settings.val_ratio))) if settings.val_ratio > 0 else 0
    n_train = min(n_train, n_groups - n_val - 1)
    parts = {
        "train": groups[:n_train],
        "val": groups[n_train:n_train + n_val],
        "test": groups[n_train + n_val:],
    }
    result = {name: np.array(sorted(i for g in parts[name] for i in g), dtype=int) for name in SPLIT_NAMES}
    if len(result["val"]) == 0:
        # 検証が0の場合は学習の一部を検証に回さず、学習データで打ち切り判定をする
        result["val"] = result["train"].copy()
    return result


def split_table(wafers: pd.DataFrame, split: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name in SPLIT_NAMES:
        for i in split[name]:
            rows.append({"split": name, "Wafer": wafers.at[i, "Wafer"], "Lot": wafers.at[i, "Lot"],
                         "DateTime": wafers.at[i, "DateTime"]})
    return pd.DataFrame(rows)
