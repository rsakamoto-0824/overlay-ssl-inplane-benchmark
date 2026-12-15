"""前処理・6パラ・隠し方・入力パターン・モデルの形・分割の自動テスト（模擬データのみ使用）。"""

import numpy as np
import pandas as pd
import pytest
import torch

from ovl_ssl import demo_data, io_loader
from ovl_ssl.config import ExperimentSettings, PreprocessSettings, SplitSettings, TrainSettings
from ovl_ssl.experiment import run_experiment
from ovl_ssl.models import build_model
from ovl_ssl.preprocess import neighbor_median_residual, preprocess
from ovl_ssl.representation import Representation, make_hidden
from ovl_ssl.shot_linear import fit_shot_params, params_to_marks
from ovl_ssl.split import split_wafers

MARK_UV = torch.tensor([[-12.0, 15.0], [12.0, 15.0], [-12.0, -15.0], [12.0, -15.0]])


@pytest.fixture(scope="module")
def dataset():
    table = io_loader.normalize_table(demo_data.generate(12, seed=1))
    return preprocess(table, PreprocessSettings())


def _row(**kw):
    base = dict(Wafer="W-01", DateTime="2026/01/01 00:00:00", shotNo=1, Direction=1, Xmm=0.0, Ymm=0.0,
                markNo=1, markXmm=-12.0, markYmm=15.0, measX=1.0, measY=2.0, StsX=0, StsY=0)
    base.update(kw)
    return base


def test_missing_columns_are_reported():
    with pytest.raises(ValueError, match="必須の項目"):
        io_loader.normalize_table(pd.DataFrame([{"Wafer": "a"}]))


def test_status_outside_and_duplicates():
    rows = [
        _row(measX=1.0), _row(measX=3.0),                       # 重複 → 平均 2.0
        _row(markNo=2, markXmm=12.0, StsX=-1, measX=0.0),       # 未計測 → NaN（0 として扱わない）
        _row(shotNo=2, Xmm=140.0, Ymm=0.0, markXmm=12.0),        # r = 152 mm → 除外
    ]
    table = io_loader.normalize_table(pd.DataFrame(rows))
    ds = preprocess(table, PreprocessSettings(outlier_method="none", min_valid_ratio=0.0))
    assert ds.log["duplicate_rows_merged"] == 1
    assert ds.log["outside_wafer_rows"] == 1
    assert ds.values.shape == (1, 1, 2, 2)
    m1 = int(np.argmin(np.abs(ds.mark_uv[:, 0] + 12.0)))
    assert ds.values[0, 0, m1, 0] == pytest.approx(2.0)
    assert np.isnan(ds.values[0, 0, 1 - m1, 0])
    assert ds.values[0, 0, 1 - m1, 1] == pytest.approx(2.0)


def test_shot_params_roundtrip():
    params = torch.tensor([[[3.0, -2.0, 0.1, -0.2, 0.05, 0.07]]])
    marks = params_to_marks(params, MARK_UV)
    fitted, ok = fit_shot_params(marks, torch.ones_like(marks, dtype=torch.bool), MARK_UV)
    assert ok.all()
    assert torch.allclose(fitted, params, atol=1e-5)
    # 1点欠けても3点で解ける。2点欠けると解けない
    valid = torch.ones_like(marks, dtype=torch.bool)
    valid[..., 0, :] = False
    fitted3, ok3 = fit_shot_params(marks, valid, MARK_UV)
    assert ok3.all() and torch.allclose(fitted3, params, atol=1e-4)
    valid[..., 1, :] = False
    _, ok2 = fit_shot_params(marks, valid, MARK_UV)
    assert not ok2.any()


def test_neighbor_median_finds_single_outlier():
    shot_xy = np.array([[i * 26.0, j * 33.0] for i in range(-2, 3) for j in range(-2, 3)])
    rng = np.random.default_rng(0)
    values = rng.normal(0, 0.5, size=(len(shot_xy), 4))
    values[12, 3] += 30.0
    residual = neighbor_median_residual(values, shot_xy)
    assert np.unravel_index(np.argmax(np.abs(residual)), residual.shape) == (12, 3)


@pytest.mark.parametrize("mode", ["shot", "mark"])
def test_hidden_is_subset_of_valid(mode):
    valid = torch.ones(3, 20, 4, 2, dtype=torch.bool)
    valid[0, 5] = False
    hidden = make_hidden(valid, mode, 0.3, torch.Generator().manual_seed(0))
    assert not (hidden & ~valid).any()
    assert torch.equal(hidden[..., 0], hidden[..., 1])
    if mode == "shot":
        # Shot を隠すときは、その Shot の有効な Mark をすべて隠す
        shot_hidden = hidden[..., 0].any(-1, keepdim=True)
        assert torch.equal(hidden[..., 0], shot_hidden & valid[..., 0])
    assert (hidden.reshape(3, -1).any(1)).all()


@pytest.mark.parametrize("rep_name", ["mark", "shot6", "shotch"])
@pytest.mark.parametrize("model_name", ["point_transformer", "unet"])
@pytest.mark.parametrize("use_scan", [False, True])
def test_shapes_and_no_leak(dataset, rep_name, model_name, use_scan):
    rep = Representation(rep_name, dataset.shot_xy, dataset.mark_uv, use_scan)
    vals = torch.tensor(np.nan_to_num(dataset.values[:2]), dtype=torch.float32)
    valid = torch.tensor(dataset.valid[:2])
    direction = torch.tensor(dataset.direction[:2], dtype=torch.float32)
    hidden = make_hidden(valid, "shot", 0.3, torch.Generator().manual_seed(0))
    tokens = rep.encode(vals, valid & ~hidden, direction)
    assert tokens.shape == (2, rep.n_tokens, rep.in_features)
    # 隠した点の値を変えても入力が変わらない（答えが漏れない）
    tokens2 = rep.encode(vals + hidden.float() * 100, valid & ~hidden, direction)
    assert torch.allclose(tokens, tokens2)
    model = build_model(model_name, rep.in_features, rep.out_features, rep.geometry, TrainSettings(hidden_dim=16, unet_base_channels=8))
    pred = rep.decode(model(tokens))
    assert pred.shape == vals.shape


def test_split_has_no_overlap(dataset):
    for unit in ["wafer", "lot", "time"]:
        if unit == "lot" and dataset.wafers["Lot"].nunique() < 3:
            continue
        split = split_wafers(dataset.wafers, SplitSettings(unit=unit))
        sets = [set(split[k]) for k in ("train", "val", "test")]
        assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
        assert sum(len(s) for s in sets) == len(dataset.wafers)


def test_lot_split_keeps_lot_together():
    wafers = pd.DataFrame({"Wafer": [f"L{i // 4}-{i}" for i in range(20)], "Lot": [f"L{i // 4}" for i in range(20)],
                           "DateTime": pd.date_range("2026-01-01", periods=20, freq="h")})
    split = split_wafers(wafers, SplitSettings(unit="lot"))
    lots = {k: set(wafers.loc[v, "Lot"]) for k, v in split.items()}
    assert not (lots["train"] & lots["test"]) and not (lots["val"] & lots["test"])


def test_run_experiment_small(dataset):
    settings = ExperimentSettings.from_dict({
        "representations": ["shot6"], "models": ["unet"], "mask_modes": ["mark"], "scan_options": [True],
        "split": {"train_ratio": 0.6, "val_ratio": 0.2},
        "train": {"epochs": 2, "hidden_dim": 16, "unet_base_channels": 8, "eval_repeats": 2},
    })
    events = []
    result = run_experiment(dataset, settings, events.append)
    assert {"baseline_lucas_gpr|mark", "shot6|unet|mark|scan"} == set(result.summary["condition"])
    assert any(e["type"] == "epoch" for e in events)
    assert np.isfinite(result.summary["rmse_x_nm"]).all()


def test_gpr_baseline_uses_scan_and_mark_effects():
    """Scan 方向と Mark 番号の一定のずれだけを持つ Wafer なら、隠した点もそのずれで推定できる。"""
    from ovl_ssl import gpr_baseline
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(-4, 5) * 26.0, np.arange(-3, 4) * 33.0)
    shot_xy = np.column_stack([gx.ravel(), gy.ravel()])
    shot_xy = shot_xy[np.hypot(*shot_xy.T) < 120]
    mark_uv = np.array([[-12, -15], [12, -15], [12, 15], [-12, 15]], dtype=float)
    mark_xy = shot_xy[:, None, :] + mark_uv[None, :, :]
    n_s = len(shot_xy)
    direction = np.where(np.argsort(np.argsort(shot_xy[:, 0])) % 2 == 0, 1.0, -1.0)[None, :]
    effect = np.array([3.0, -2.0, 1.0, -2.0])[None, None, :, None] + 4.0 * direction[:, :, None, None]
    values = effect + rng.normal(0, 0.1, size=(1, n_s, 4, 2))
    hidden = np.zeros_like(values, dtype=bool)
    hidden[0, ::3] = True
    pred = gpr_baseline.predict_wafers(values, hidden, mark_xy, direction)
    rmse = np.sqrt(np.mean((pred[hidden] - values[hidden]) ** 2))
    assert rmse < 0.5
