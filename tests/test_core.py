"""前処理・6パラ・隠し方・入力パターン・モデルの形・分割の自動テスト（模擬データのみ使用）。"""

import numpy as np
import pandas as pd
import pytest
import torch

from ovl_ssl import demo_data, ensemble, evaluation, io_loader, learning_curve
from ovl_ssl.config import NORMALIZATIONS, ExperimentSettings, GprSettings, PreprocessSettings, SplitSettings, TrainSettings
from ovl_ssl.experiment import Normalizer, run_experiment
from ovl_ssl.models import build_model
from ovl_ssl.preprocess import neighbor_median_residual, preprocess
from ovl_ssl.representation import Representation, make_hidden, make_sampling_plan
from ovl_ssl.shot_layout import mark_tiles
from ovl_ssl.shot_linear import fit_shot_params, params_to_marks
from ovl_ssl.split import split_wafers
from ovl_ssl.training import Part, _epoch_order, forward, mix_wafers, predict

SMALL_MODELS = TrainSettings(hidden_dim=16, pt_blocks=1, unet_base_channels=8, mae_dim=24, mae_depth=1, mae_decoder_dim=24,
                             mae_decoder_depth=1, pmae_dim=24, pmae_depth=1, pmae_decoder_depth=1, pmae_groups=24)
SMALL_TRAIN = {"device": "cpu", "epochs": 2, "pretrain_epochs": 2, "hidden_dim": 16, "pt_blocks": 1, "unet_base_channels": 8, "mae_dim": 24,
               "mae_depth": 1, "mae_decoder_dim": 24, "mae_decoder_depth": 1, "pmae_dim": 24, "pmae_depth": 1,
               "pmae_decoder_depth": 1, "pmae_groups": 24, "eval_repeats": 2, "sweep_ratios": [0.5]}
MARK_UV = torch.tensor([[-12.0, 15.0], [12.0, 15.0], [-12.0, -15.0], [12.0, -15.0]])


@pytest.fixture(scope="module")
def dataset():
    table = io_loader.normalize_table(demo_data.generate_production(12, seed=1))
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
@pytest.mark.parametrize("model_name", ["point_transformer", "unet", "mae", "pointmae"])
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
    model = build_model(model_name, rep.in_features, rep.out_features, rep.geometry, SMALL_MODELS)
    pred = rep.decode(model(tokens))
    assert pred.shape == vals.shape and torch.isfinite(pred).all()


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
        "models": ["unet", "mae"], "mask_modes": ["mark", "plan"], "regimes": ["pretrain", "scratch"],
        "split": {"train_ratio": 0.6, "val_ratio": 0.2}, "train": {**SMALL_TRAIN, "n_seeds": 2},
    })
    events = []
    result = run_experiment(dataset, settings, events.append)
    s = result.summary
    assert len(s) == 2 * (3 + 2 * 2 + 2 * 2)                          # 隠し方2 ×（GPR 3 ＋ モデル2×進め方2 ＋ アンサンブル2×進め方2）
    assert np.isfinite(s[["rmse_x_nm", "rmse_y_nm"]]).all().all()
    assert set(s.loc[s["condition"].str.startswith("gpr_interaction|"), "verdict"]) == {"基準"}
    assert s.loc[s["kind"] == "nn", "rmse_seed_sd_nm"].notna().all()
    stages = {e["stage"] for e in events if e["type"] == "epoch"}
    assert stages == {"pretrain", "regression"}
    assert set(result.sweep["hidden_ratio"]) == {0.5, 0.7}
    # すべての手法を同じ点で評価している
    counts = result.points[result.points["seed"] == 0].groupby("condition").size()
    for mode in ("mark", "plan"):
        assert counts[[c for c in counts.index if f"|{mode}" in c]].nunique() == 1
    assert len([e for e in events if e["type"] == "condition_end"]) == events[0]["n_conditions"]


def test_ensemble_weights_are_fitted_on_masked_points():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(3, 40, 2))
    good, noisy, wrong = truth + rng.normal(0, 0.1, truth.shape), truth + rng.normal(0, 0.2, truth.shape), -truth
    mask = np.ones_like(truth, dtype=bool)
    mask[0] = False
    truth_with_gap = np.where(mask, truth, np.nan)                    # 評価しない点の値は使わない
    weights = ensemble.fit_weights([good, noisy, wrong], truth_with_gap, mask)
    assert weights.sum() == pytest.approx(1) and (weights >= 0).all()
    assert weights[0] == pytest.approx(0.8, abs=0.1) and weights[2] < 0.01     # 誤差の分散の逆数に近い
    combined = ensemble.combine([good, noisy, wrong], weights)
    assert evaluation.rmse(combined[mask] - truth[mask]) < evaluation.rmse(good[mask] - truth[mask])
    assert np.allclose(ensemble.fit_weights([good, noisy], truth, np.zeros_like(mask)), 0.5)


@pytest.mark.parametrize("kind", list(NORMALIZATIONS))
def test_normalization_never_uses_hidden_values(dataset, kind):
    """隠した点の値を変えても推定値は変わらない。元の単位へ正しく戻る。"""
    normalizer = Normalizer.fit(dataset.values, kind)
    part = normalizer.to_part(dataset)
    restored = normalizer.denorm(part.values.numpy())
    assert np.allclose(restored[dataset.valid], dataset.values[dataset.valid], atol=1e-4)
    rep = Representation("shotch", dataset.shot_xy, dataset.mark_uv, True)
    model = build_model("mae", rep.in_features, rep.out_features, rep.geometry, SMALL_MODELS).eval()
    hidden = make_hidden(part.valid, "shot", 0.6, torch.Generator().manual_seed(0))
    changed = Part(torch.where(hidden, part.values + 50.0, part.values), part.valid, part.direction, part.per_wafer)
    assert np.allclose(predict(model, rep, part, hidden), predict(model, rep, changed, hidden))


def test_per_wafer_normalization_follows_shift_and_scale(dataset):
    """Wafer ごとの標準化では、Wafer 全体のずれと大きさが変わると、推定値も同じだけ変わる。"""
    part = Normalizer.fit(dataset.values, "wafer").to_part(dataset)
    moved = Part(torch.where(part.valid, part.values * 2.0 + 3.0, part.values), part.valid, part.direction, True)
    rep = Representation("shotch", dataset.shot_xy, dataset.mark_uv, True)
    model = build_model("mae", rep.in_features, rep.out_features, rep.geometry, SMALL_MODELS).eval()
    hidden = make_hidden(part.valid, "shot", 0.6, torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.allclose(forward(model, rep, moved, hidden), forward(model, rep, part, hidden) * 2.0 + 3.0, atol=1e-3)


def test_position_normalization_removes_the_common_map():
    common = np.random.default_rng(0).normal(0, 3, (30, 4, 2))
    noise = np.random.default_rng(1).normal(0, 1, (200, 30, 4, 2)) * np.linspace(0.5, 2, 30)[:, None, None]
    values = common + noise
    values[:195, 0, 0] = np.nan                                       # 計測が少ない位置は全体の標準偏差を使う
    by_mean, by_both = Normalizer.fit(values, "position_mean"), Normalizer.fit(values, "position")
    assert np.allclose(by_mean.mean[1:], common[1:], atol=0.5) and by_mean.std.shape == (2,)
    assert np.allclose(by_both.std[1:], np.linspace(0.5, 2, 30)[1:, None, None], rtol=0.25)
    assert np.allclose(by_both.std[0, 0], by_mean.std)


def test_normalizations_are_compared(dataset):
    settings = ExperimentSettings.from_dict({
        "models": ["unet", "mae"], "normalizations": ["global", "position_mean", "wafer"],
        "gpr": {"variants": ["gpr_interaction"]}, "split": {"train_ratio": 0.6, "val_ratio": 0.2}, "train": SMALL_TRAIN})
    result = run_experiment(dataset, settings, lambda e: None)
    table = result.normalization_trend
    assert len(table) == 3 * (2 + 2)                                  # 標準化3 ×（モデル2 ＋ アンサンブル2）
    assert (table.groupby("base_key")["normalization"].nunique() == 3).all()
    assert (table.loc[table["normalization"] == "global", "change_pct"] == 0).all()
    assert table.loc[table["kind"] == "nn", "val_rmse_nm"].notna().all()


def test_learning_curve_subsets_are_nested_and_steps_are_equal():
    small, large = learning_curve.pick_wafers(50, 10, 3), learning_curve.pick_wafers(50, 25, 3)
    assert len(small) == 10 and set(small) <= set(large)
    assert learning_curve.sizes([40, 10, 10, 50, 99], 50) == [10, 40]
    order = _epoch_order(7, 20, torch.Generator().manual_seed(0))
    assert len(order) == 20 and set(order[:7].tolist()) == set(range(7))


def test_learning_curve_results(dataset):
    settings = ExperimentSettings.from_dict({
        "models": ["unet", "mae"], "split": {"train_ratio": 0.6, "val_ratio": 0.1},
        "train": {**SMALL_TRAIN, "n_seeds": 2, "curve_counts": [4, 5, 99]}})
    events = []
    result = run_experiment(dataset, settings, events.append)
    total, test_wafers = len(result.split["train"]), len(result.split["test"])
    curve = result.curve
    assert set(curve["train_wafers"]) == {4, 5, total}
    assert (curve.groupby("condition").size() == 3).all()
    full = curve[curve["train_wafers"] == total].set_index("condition")["rmse_mean_nm"]
    assert np.allclose(full, result.summary.set_index("condition")["rmse_mean_nm"][full.index])
    bench = curve[curve["condition"] == "gpr_interaction|shot"]
    assert bench["rmse_mean_nm"].nunique() == 1                       # 基準は学習 Wafer を使わない
    assert len(result.curve_trend) == 2 + 2 + 1                       # 学習手法2、アンサンブル2、平均を差し引く GPR
    assert set(result.curve_trend["total_verdict"]) <= {"改善", "悪化", "差は明確でない", "Wafer が少なく判定できません"}
    assert test_wafers >= 2
    assert len([e for e in events if e["type"] == "condition_end"]) == events[0]["n_conditions"] == 3 + 2 * 2 * 3


def test_auto_representation_is_not_trained_twice():
    from ovl_ssl.experiment import all_conditions
    settings = ExperimentSettings(representations=["auto", "shotch"], models=["mae", "pointmae"])
    assert [(c.model, c.representation) for c in all_conditions(settings)] == [
        ("mae", "shotch"), ("pointmae", "mark"), ("pointmae", "shotch")]


@pytest.mark.parametrize("model_name", ["mae", "pointmae"])
def test_encoder_ignores_hidden_and_padding(dataset, model_name):
    """見えている数が違う Wafer を一緒に計算しても、1枚ずつの計算と同じ結果になる（詰め物が影響しない）。"""
    rep = Representation("mark" if model_name == "pointmae" else "shotch", dataset.shot_xy, dataset.mark_uv, True)
    vals = torch.tensor(np.nan_to_num(dataset.values[:2]), dtype=torch.float32)
    valid, direction = torch.tensor(dataset.valid[:2]), torch.tensor(dataset.direction[:2], dtype=torch.float32)
    gen = torch.Generator().manual_seed(0)
    hidden = torch.cat([make_hidden(valid[:1], "shot", 0.3, gen), make_hidden(valid[1:], "shot", 0.9, gen)])
    model = build_model(model_name, rep.in_features, rep.out_features, rep.geometry, SMALL_MODELS).eval()
    with torch.no_grad():
        together = model(rep.encode(vals, valid & ~hidden, direction))
        alone = model(rep.encode(vals[1:], (valid & ~hidden)[1:], direction[1:]))
        nothing = model(rep.encode(vals, torch.zeros_like(valid), direction))
    assert torch.allclose(together[1:], alone, atol=1e-5)
    assert torch.isfinite(nothing).all()


def test_sampling_plan_is_shared_and_can_be_given(dataset):
    valid = torch.tensor(dataset.valid)
    gen = torch.Generator().manual_seed(0)
    plan = make_sampling_plan(dataset.shot_xy, dataset.shot_no, [])
    few, many = make_hidden(valid, "plan", 0.8, gen, plan), make_hidden(valid, "plan", 0.4, gen, plan)
    assert not (many & ~few).any()                                     # 計測を増やすと、前の計測 Shot に追加される
    chosen = [int(v) for v in dataset.shot_no[[3, 20, 40]]]
    fixed = make_hidden(valid, "plan", 0.5, gen, make_sampling_plan(dataset.shot_xy, dataset.shot_no, chosen))
    seen = (valid & ~fixed).any(dim=(0, 2, 3))
    assert set(dataset.shot_no[seen.numpy()]) == set(chosen)
    with pytest.raises(ValueError, match="shotNo"):
        make_sampling_plan(dataset.shot_xy, dataset.shot_no, [9999])


def test_mixing_keeps_constant_effects_and_masks():
    """どの Wafer にも共通の値は、水増ししても変わらない。無効な点は無効のまま。"""
    values = torch.full((6, 10, 4, 2), 3.0)
    valid = torch.ones_like(values, dtype=torch.bool)
    valid[0, 0] = False
    pool = Part(values, valid, torch.ones(6, 10))
    mixed = mix_wafers(pool.take(torch.arange(6)), pool, 1.0, torch.Generator().manual_seed(0))
    assert torch.allclose(mixed.values[mixed.valid], torch.tensor(3.0))
    assert not mixed.valid[0, 0].any()


def test_convergence_verdicts():
    def history(scores, epochs=100, **extra):
        return [{"stage": "regression", "stage_epoch": i + 1, "stage_epochs": epochs, "val_rmse_x_nm": v,
                 "val_rmse_y_nm": v, "val_loss": v, "train_loss": v, **extra}
                for i, v in enumerate(scores)]
    assert evaluation.convergence(history(np.linspace(3, 1, 100)), 20)["status"] == "未収束"
    assert evaluation.convergence(history([3, 2, 1] + [1.2] * 30), 20)["status"] == "収束"
    assert evaluation.convergence(history([3, 2, 1] + [0.999] * 30), 60)["status"] == "ほぼ収束"
    assert evaluation.convergence(history([3, 2]), 20)["status"] == "未収束"
    # 始める前の重みが最良のまま打ち切った場合は、「最大エポックまで学習した」と書かない
    unchanged = evaluation.convergence(history([1.2] * 20, best_epoch=0), 20)
    assert "早期終了しました" in unchanged["detail"] and "事前学習の重み" in unchanged["detail"] and unchanged["best_epoch"] == 0


def test_comparison_uses_paired_wafers():
    wafers = [f"W{i}" for i in range(12)]
    frame = pd.concat([pd.DataFrame({"condition": k, "Wafer": wafers, "rmse_x_nm": np.arange(12) + s, "rmse_y_nm": np.arange(12) + s})
                       for k, s in (("base", 2.0), ("better", 1.5))])
    out = evaluation.compare_with_benchmark(frame, "better", "base")
    assert out["verdict"] == "基準より良い" and out["wafers_better"] == 12
    assert out["diff_low_nm"] == pytest.approx(-0.5) and out["diff_high_nm"] == pytest.approx(-0.5)


def test_mark_tiles_cover_the_shot(dataset):
    tiles = mark_tiles(dataset.shot_xy, dataset.mark_uv)
    xy = dataset.mark_xy.reshape(-1, 2)
    assert ((tiles[:, 0] < xy[:, 0]) & (xy[:, 0] < tiles[:, 2]) & (tiles[:, 1] < xy[:, 1]) & (xy[:, 1] < tiles[:, 3])).all()
    area = ((tiles[:, 2] - tiles[:, 0]) * (tiles[:, 3] - tiles[:, 1])).reshape(len(dataset.shot_xy), -1).sum(axis=1)
    assert np.allclose(area, 26.0 * 33.0)


@pytest.mark.parametrize("bad", [{"train": {"mae_dim": 50}}, {"train": {"sweep_ratios": [1.2]}}, {"gpr": {"variants": ["gpr_additive"]}},
                                 {"gpr": {"kernel": "x"}}, {"train": {"pretrain_epochs": 0}}])
def test_invalid_settings(bad):
    with pytest.raises(ValueError):
        ExperimentSettings.from_dict(bad).validate()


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
    pred, records = gpr_baseline.predict_wafers(values, hidden, mark_xy, direction)
    rmse = np.sqrt(np.mean((pred[hidden] - values[hidden]) ** 2))
    assert rmse < 0.5 and all(r["converged"] for r in records)
    # Scan×Mark の交互作用があるときは、交互作用の項を入れた式だけが推定できる
    combined = values + np.array([2.0, -2.0, -2.0, 2.0])[None, None, :, None] * direction[:, :, None, None]
    def error(interaction):
        p, _ = gpr_baseline.predict_wafers(combined, hidden, mark_xy, direction, interaction=interaction)
        return np.sqrt(np.mean((p[hidden] - combined[hidden]) ** 2))
    assert error(True) < 0.5 and error(False) > 1.5


@pytest.mark.parametrize("kernel", ["matern52", "matern32", "rbf"])
def test_gpr_gradient(kernel):
    """尤度の勾配が数値微分と一致する。"""
    from scipy.optimize import check_grad
    from ovl_ssl import gpr_baseline as g
    rng = np.random.default_rng(1)
    feats, scan, mark = rng.normal(size=(30, 3)), rng.integers(0, 2, 30), rng.integers(0, 4, 30)
    gp = g.AdditiveGP(feats, g.categorical_terms(scan, mark, scan, mark, True), GprSettings(kernel=kernel))
    y, p = rng.normal(size=30), np.array([0.2, 0.1, -0.5, -0.3, -0.8, -0.4])
    assert check_grad(lambda q: gp.objective(q, y)[0], lambda q: gp.objective(q, y)[1], p) < 1e-4
