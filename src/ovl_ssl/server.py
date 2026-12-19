"""画面（web/）と計算をつなぐローカルサーバー（127.0.0.1 のみで待ち受け）。

起動: python -m ovl_ssl.server [--port 8765] [--open]
Tauri 版はこのサーバーを子プロセスとして起動し、画面に表示する。
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
import traceback
import warnings
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import demo_data, experiment, io_loader, result_store
from .config import (
    DEVICES, ENSEMBLES, GPR_BENCHMARK, GPR_KERNELS, GPR_VARIANTS, MASK_MODES, MODELS, NORMALIZATION_SHORT_NAMES, NORMALIZATIONS,
    REGIMES, REPRESENTATIONS, RESULTS_DIR, SERVER_HOST, SERVER_PORT, WEB_DIR, ExperimentSettings, PreprocessSettings, SplitSettings,
)
from .preprocess import WaferDataset, preprocess, summary_table
from .shot_layout import mark_tiles
from .split import split_table, split_wafers

MAX_OUTLIER_ROWS = 2000
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MIN_DEMO_WAFERS, MAX_DEMO_WAFERS = 3, 3000
MEAN_MAP, STD_MAP = "__mean__", "__std__"     # 前処理の Wafer Map で選べる、全 Wafer の平均・標準偏差
EXCEL_POINT_REPEAT = 0          # Excel にはテスト点の最初の隠し方だけを書く（行数制限のため）


class AppState:
    """1人で使うデスクトップアプリなので、状態はプロセス内に1つだけ持つ。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.table: pd.DataFrame | None = None
        self.source = ""
        self.result_source = ""
        self.dataset: WaferDataset | None = None
        self.preprocess_settings = PreprocessSettings()
        self.result: experiment.ExperimentResult | None = None
        self.result_dataset: WaferDataset | None = None
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.reset_progress()

    def reset_progress(self, status: str = "idle"):
        self.progress = {"status": status, "message": "", "started_at": None, "finished_at": None,
                         "n_conditions": 0, "current": None, "conditions": {}, "order": [],
                         "split": None, "normalizer": None, "saved_to": None}


STATE = AppState()
app = FastAPI(title="重ね合わせ 面内推定の比較")


@app.middleware("http")
async def always_revalidate(request: Request, call_next):
    """アプリを更新したあとに、前の版の画面（JavaScript など）が使われ続けないようにする。"""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


# ---------- 共通 ----------
def jsonable(obj):
    """NaN・numpy・日時を JSON にできる形へ変換する。"""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, pd.DataFrame):
        return jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, (pd.Timestamp, datetime)):
        return None if pd.isna(obj) else obj.strftime("%Y/%m/%d %H:%M:%S")
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is pd.NaT:
        return None
    return obj


def ok(payload: dict) -> JSONResponse:
    return JSONResponse(jsonable(payload))


def fail(message: str, status: int = 400):
    raise HTTPException(status_code=status, detail=message)


def require_dataset() -> WaferDataset:
    if STATE.dataset is None:
        fail("先にデータを読み込み、前処理を実行してください。")
    return STATE.dataset


def _loaded(table: pd.DataFrame, source: str) -> JSONResponse:
    with STATE.lock:
        STATE.table, STATE.source, STATE.dataset = table, source, None
    return ok({"source": source, "rows": len(table), "wafers": table["Wafer"].nunique(),
               "columns": list(table.columns), "preview": table.head(20)})


# ---------- 選択肢 ----------
@app.get("/api/options")
def options():
    return ok({"representations": REPRESENTATIONS, "models": MODELS, "mask_modes": MASK_MODES,
               "regimes": REGIMES, "gpr_variants": GPR_VARIANTS, "gpr_kernels": GPR_KERNELS, "ensembles": ENSEMBLES,
               "normalizations": NORMALIZATIONS, "normalization_names": NORMALIZATION_SHORT_NAMES, "devices": DEVICES,
               "gpr_benchmark": GPR_BENCHMARK, "scenarios": demo_data.SCENARIOS,
               "defaults": ExperimentSettings().to_dict(), "odbc": io_loader.list_odbc_sources()})


# ---------- 1. 読み込み ----------
@app.post("/api/load/excel")
async def load_excel(file: UploadFile = File(...), sheet: str = Form("")):
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        fail("ファイルが大きすぎます（200 MB まで）。")
    if not (file.filename or "").lower().endswith((".xlsx", ".xlsm", ".xls")):
        fail("Excel ファイル（.xlsx）を選んでください。")
    try:
        table = io_loader.load_excel(content, sheet.strip() or 0)
    except Exception as exc:  # 読み込みエラーは画面に表示する
        fail(f"Excel を読めませんでした: {exc}")
    return _loaded(table, f"Excel: {file.filename}")


@app.post("/api/load/odbc")
def load_odbc(body: dict):
    try:
        table = io_loader.load_odbc(body.get("sql", ""), str(body.get("dsn", "")))
    except Exception as exc:
        fail(f"ODBC で取得できませんでした: {exc}")
    return _loaded(table, "ODBC")


def _demo_table(body: dict) -> tuple[pd.DataFrame, str]:
    n = int(body.get("wafers", 150))
    if not MIN_DEMO_WAFERS <= n <= MAX_DEMO_WAFERS:
        fail(f"模擬データの Wafer 数は {MIN_DEMO_WAFERS}〜{MAX_DEMO_WAFERS} にしてください。")
    scenario, shared = str(body.get("scenario", "production")), float(body.get("shared_ratio", 0.5))
    try:
        table = demo_data.generate_scenario(scenario, n, seed=int(body.get("seed", 0)), shared_ratio=shared)
    except ValueError as exc:
        fail(str(exc))
    detail = f"、共通の傾向 {shared:.0%}" if scenario == "production" else ""
    return table, f"模擬データ（{n} 枚{detail}）"


@app.post("/api/load/demo")
def load_demo(body: dict):
    table, source = _demo_table(body)
    return _loaded(io_loader.normalize_table(table), source)


@app.post("/api/demo_excel")
def demo_excel(body: dict):
    """入力の形を確かめるための Excel を保存する（模擬データ）。"""
    table, _ = _demo_table(body)
    folder = RESULTS_DIR.parent / "samples"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"sample_overlay_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
    table.to_excel(path, index=False)
    return ok({"saved_to": str(path)})


# ---------- 2. 前処理 ----------
@app.post("/api/preprocess")
def run_preprocess(body: dict):
    if STATE.table is None:
        fail("先にデータを読み込んでください。")
    try:
        settings = PreprocessSettings(**body)
        ds = preprocess(STATE.table, settings)
    except Exception as exc:
        fail(f"前処理でエラー: {exc}")
    with STATE.lock:
        STATE.dataset, STATE.preprocess_settings = ds, settings
    return ok({"log": ds.log, "summary": summary_table(ds), "outliers": ds.outliers.head(MAX_OUTLIER_ROWS),
               "n_outliers": len(ds.outliers), "layout": _layout(ds)})


def _layout(ds: WaferDataset) -> dict:
    return {"shot_xy": ds.shot_xy, "mark_uv": ds.mark_uv, "shot_no": ds.shot_no, "tiles": mark_tiles(ds.shot_xy, ds.mark_uv)}


@app.get("/api/wafer_map")
def wafer_map(wafer: str):
    ds = require_dataset()
    if wafer in (MEAN_MAP, STD_MAP):
        return _aggregate_map(ds, wafer)
    hits = np.nonzero(ds.wafers["Wafer"].to_numpy() == wafer)[0]
    if len(hits) == 0:
        fail(f"Wafer が見つかりません: {wafer}")
    w = int(hits[0])
    xy = ds.mark_xy.reshape(-1, 2)
    vals = ds.values[w].reshape(-1, 2)
    outliers = ds.outliers[ds.outliers["Wafer"] == wafer]
    return ok({"wafer": wafer, "x": xy[:, 0], "y": xy[:, 1], "dx": vals[:, 0], "dy": vals[:, 1],
               "direction": np.repeat(ds.direction[w], ds.mark_uv.shape[0]), "outliers": outliers,
               "tiles": mark_tiles(ds.shot_xy, ds.mark_uv)})


def _aggregate_map(ds: WaferDataset, kind: str):
    """全 Wafer の平均（共通の面内傾向）か標準偏差（Wafer ごとのばらつき）。"""
    count = ds.valid.sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 一度も計測のない位置は NaN のまま表示しない
        values = np.nanmean(ds.values, axis=0) if kind == MEAN_MAP else np.nanstd(ds.values, axis=0)
    values = np.where(count > 0, values, np.nan).reshape(-1, 2)
    xy = ds.mark_xy.reshape(-1, 2)
    return ok({"wafer": kind, "x": xy[:, 0], "y": xy[:, 1], "dx": values[:, 0], "dy": values[:, 1],
               "direction": None, "outliers": [], "tiles": mark_tiles(ds.shot_xy, ds.mark_uv)})


# ---------- 3. 分割 ----------
@app.post("/api/split")
def preview_split(body: dict):
    ds = require_dataset()
    try:
        split = split_wafers(ds.wafers, SplitSettings(**body))
    except Exception as exc:
        fail(str(exc))
    table = split_table(ds.wafers, split)
    counts = table.groupby("split").agg(wafers=("Wafer", "count"), lots=("Lot", "nunique")).reset_index()
    return ok({"counts": counts, "table": table})


# ---------- 4. 学習 ----------
@app.post("/api/train")
def start_training(body: dict):
    ds = require_dataset()
    if STATE.thread is not None and STATE.thread.is_alive():
        fail("学習を実行中です。終わるか中止してから始めてください。")
    try:
        settings = ExperimentSettings.from_dict(body)
        settings.preprocess = STATE.preprocess_settings   # 記録用（前処理は実行済み）
        settings.validate()
    except Exception as exc:
        fail(f"設定が正しくありません: {exc}")
    STATE.stop_event.clear()
    STATE.reset_progress("running")
    STATE.progress["started_at"] = time.time()
    STATE.result = None
    STATE.thread = threading.Thread(target=_train_worker, args=(ds, settings, STATE.source), daemon=True)
    STATE.thread.start()
    return ok({"status": "running"})


def _on_progress(event: dict):
    p = STATE.progress
    with STATE.lock:
        kind = event["type"]
        if kind == "start":
            p.update(n_conditions=event["n_conditions"], split=event["split"], normalizer=event["normalizer"])
            return
        if kind == "condition_start":
            p["current"] = event["key"]
            p["order"].append(event["key"])
            p["conditions"][event["key"]] = {
                "label": event["label"], "status": "running", "kind": event["kind"], "parameters": event["parameters"],
                "max_epochs": event.get("max_epochs"), "pretrain_epochs": event.get("pretrain_epochs", 0),
                "history": [], "done": 0, "total": 0, "convergence": None, "seconds": None}
            return
        condition = p["conditions"][event["key"]]
        if kind == "epoch":
            condition["history"].append({k: v for k, v in event.items() if k not in ("type", "key")})
        elif kind == "gpr_progress":
            condition.update(done=event["done"], total=event["total"])
        elif kind == "condition_end":
            condition.update(status="done", convergence=event["convergence"], seconds=event["seconds"])


def _train_worker(ds: WaferDataset, settings: ExperimentSettings, source: str):
    try:
        result = experiment.run_experiment(ds, settings, _on_progress, STATE.stop_event)
        with STATE.lock:
            STATE.result, STATE.result_dataset, STATE.result_source = result, ds, source
            STATE.progress["finished_at"] = time.time()
        saved = save_results(result, ds)
        with STATE.lock:
            STATE.progress.update(status="done", saved_to=str(saved), message="完了しました。")
    except experiment.StopRequested:
        with STATE.lock:
            STATE.progress.update(status="stopped", message="中止しました。")
    except Exception as exc:
        traceback.print_exc()
        with STATE.lock:
            STATE.progress.update(status="error", message=f"エラー: {exc}")
    finally:
        STATE.progress["finished_at"] = STATE.progress["finished_at"] or time.time()


@app.get("/api/progress")
def progress(have: str = ""):
    """have は、画面がすでに全部の履歴を持っている終了済みの条件（カンマ区切り）。長い学習で通信が重くならないよう省く。"""
    known = set(have.split(",")) if have else set()
    with STATE.lock:
        light = {**STATE.progress, "conditions": {
            k: {**c, "history": None} if k in known and c["status"] == "done" else c
            for k, c in STATE.progress["conditions"].items()}}
        snapshot = jsonable(light)
    if snapshot["started_at"]:
        end = snapshot["finished_at"] or time.time()
        snapshot["elapsed_seconds"] = round(end - snapshot["started_at"], 1)
    return JSONResponse(snapshot)


@app.post("/api/stop")
def stop():
    STATE.stop_event.set()
    return ok({"status": "stopping"})


# ---------- 5. 結果 ----------
def require_result() -> experiment.ExperimentResult:
    if STATE.result is None:
        fail("まだ結果がありません。学習を実行してください。")
    return STATE.result


def _gpr_summary(r: experiment.ExperimentResult) -> pd.DataFrame:
    """ガウス過程回帰の超パラメータの中央値（手法・隠す割合・軸ごと）。"""
    if r.gpr_fits.empty:
        return pd.DataFrame()
    values = [c for c in r.gpr_fits.columns if c.endswith(("_nm", "_mm")) or c == "n_points"]
    groups = r.gpr_fits.groupby(["condition", "hidden_ratio", "axis"])
    table = groups[values].median().join(groups[["converged", "at_bound"]].mean())
    return table.reset_index()


def _ensemble_summary(r: experiment.ExperimentResult) -> pd.DataFrame:
    """アンサンブルの重み（乱数の種を変えて繰り返したときは平均）。"""
    if r.ensemble_weights.empty:
        return pd.DataFrame()
    keys = [k for k in ("condition", "label", "mask_mode", "normalization", "hidden_ratio", "member") if k in r.ensemble_weights]
    return r.ensemble_weights.groupby(keys, sort=False)["weight"].mean().reset_index()


@app.get("/api/results")
def results():
    r = require_result()
    runs = [{k: v for k, v in c.items() if k != "history"} for c in r.conditions]
    return ok({"summary": r.summary, "per_wafer": r.per_wafer, "by_radius": r.by_radius, "sweep": r.sweep,
               "gpr_summary": _gpr_summary(r), "runs": runs, "split": {k: len(v) for k, v in r.split.items()},
               "ensemble_weights": _ensemble_summary(r), "curve": r.curve, "curve_trend": r.curve_trend,
               "normalization_trend": r.normalization_trend,
               "test_wafers": r.split["test"], "source": STATE.result_source, "settings": r.settings,
               "saved_to": STATE.progress.get("saved_to")})


@app.get("/api/compare_maps")
def compare_maps(wafer: str, mask_mode: str):
    """1枚のテスト Wafer について、実測と全手法の推定値（同じ隠し方）。"""
    r = require_result()
    ds = STATE.result_dataset
    if wafer not in r.split["test"]:
        fail(f"テスト Wafer ではありません: {wafer}")
    rows = r.summary[r.summary["mask_mode"] == mask_mode]
    if rows.empty:
        fail(f"この隠し方の結果はありません: {mask_mode}")
    w_test = r.split["test"].index(wafer)
    w_all = int(np.nonzero(ds.wafers["Wafer"].to_numpy() == wafer)[0][0])
    hidden = r.maps[rows["condition"].iat[0]]["hidden"][w_test].reshape(-1, 2).any(axis=1)
    return ok({**_map_base(ds), "true": ds.values[w_all].reshape(-1, 2).T, "hidden": hidden,
               "methods": [{"key": k, "pred": r.maps[k]["pred"][w_test].reshape(-1, 2).T} for k in rows["condition"]]})


@app.get("/api/rms_maps")
def rms_maps(mask_mode: str):
    """テスト Wafer 全体での、位置ごとの誤差の RMS（どこで外しやすいか）。"""
    r = require_result()
    ds = STATE.result_dataset
    shot_index = {int(no): i for i, no in enumerate(ds.shot_no)}
    methods = []
    for key in r.summary.loc[r.summary["mask_mode"] == mask_mode, "condition"]:
        p = r.points[r.points["condition"] == key]
        rms = np.sqrt(p.assign(sq=p["error_nm"] ** 2).groupby(["axis", "shotNo", "markIndex"])["sq"].mean())
        grid = np.full((2, len(ds.shot_no), len(ds.mark_uv)), np.nan)
        for (axis, shot, mark), value in rms.items():
            grid["XY".index(axis), shot_index[int(shot)], mark - 1] = value
        methods.append({"key": key, "rms": grid.reshape(2, -1)})
    return ok({**_map_base(ds), "methods": methods})


def _map_base(ds: WaferDataset) -> dict:
    xy = ds.mark_xy.reshape(-1, 2)
    return {"x": xy[:, 0], "y": xy[:, 1], "tiles": mark_tiles(ds.shot_xy, ds.mark_uv)}


@app.post("/api/export")
def export():
    r = require_result()
    path = save_results(r, STATE.result_dataset)
    return ok({"saved_to": str(path)})


@app.get("/api/saved")
def saved_results():
    """保存した結果の一覧（新しい順）。"""
    rows = []
    for path in sorted(RESULTS_DIR.glob(f"*/{result_store.FILE_NAME}"), reverse=True):
        try:
            info = result_store.read_info(path)
        except Exception:       # 壊れたファイルが1つあっても、ほかの結果は開けるようにする
            continue
        rows.append({"name": path.parent.name, "source": info["source"], "best": info["best"]})
    return ok({"results": rows})


@app.post("/api/saved/open")
def open_saved(body: dict):
    if STATE.thread is not None and STATE.thread.is_alive():
        fail("学習を実行中です。終わるか中止してから開いてください。")
    name = str(body.get("name", ""))
    # 一覧にある名前だけを受け付ける（保存先の外のファイルを開かせないため）
    folder = next((p for p in RESULTS_DIR.iterdir() if p.name == name), None) if RESULTS_DIR.exists() else None
    if folder is None or not (folder / result_store.FILE_NAME).exists():
        fail(f"保存した結果が見つかりません: {name}")
    try:
        result, ds, info = result_store.load(folder / result_store.FILE_NAME)
    except Exception as exc:
        fail(f"結果を開けませんでした: {exc}")
    with STATE.lock:
        STATE.result, STATE.result_dataset, STATE.result_source = result, ds, info["source"]
        STATE.progress = {**info["progress"], "status": "done", "message": "保存した結果を表示しています。", "saved_to": str(folder)}
    return ok({"name": name, "source": info["source"]})


@app.post("/api/open_folder")
def open_folder():
    """結果を保存したフォルダを、エクスプローラー（Mac は Finder）で開く。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    command = {"win32": "explorer", "darwin": "open"}.get(sys.platform, "xdg-open")
    subprocess.Popen([command, str(RESULTS_DIR)])
    return ok({"opened": str(RESULTS_DIR)})


def save_results(result: experiment.ExperimentResult, ds: WaferDataset) -> Path:
    """結果を results/<日時>/ に保存（Excel・JSON・画面に開き直すためのファイル）。"""
    folder = RESULTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    history_rows = [{"run": c["key"], "label": c["label"], **h} for c in result.conditions for h in c["history"]]
    run_rows = [{"run": c["key"], "label": c["label"], "parameters": c["parameters"], "train_seconds": c["train_seconds"],
                 **c["convergence"]} for c in result.conditions]
    settings_rows = [{"key": k, "value": json.dumps(v, ensure_ascii=False)} for k, v in result.settings.items()]
    log_rows = [{"key": k, "value": json.dumps(jsonable(v), ensure_ascii=False)} for k, v in ds.log.items()]
    points = result.points
    if not points.empty:
        points = points[points["repeat"] == EXCEL_POINT_REPEAT]
    split_rows = [{"split": k, "Wafer": w} for k, ws in result.split.items() for w in ws]
    with pd.ExcelWriter(folder / "results.xlsx") as writer:
        result.summary.to_excel(writer, sheet_name="評価サマリ", index=False)
        result.per_wafer.to_excel(writer, sheet_name="Wafer別RMSE", index=False)
        result.sweep.to_excel(writer, sheet_name="計測Shot数と誤差", index=False)
        result.by_radius.to_excel(writer, sheet_name="半径ごとの誤差", index=False)
        result.ensemble_weights.to_excel(writer, sheet_name="アンサンブルの重み", index=False)
        result.curve.to_excel(writer, sheet_name="データ量と誤差", index=False)
        result.curve_trend.to_excel(writer, sheet_name="データ量の効果", index=False)
        result.normalization_trend.to_excel(writer, sheet_name="標準化の比較", index=False)
        result.gpr_fits.to_excel(writer, sheet_name="GPRの当てはめ", index=False)
        pd.DataFrame(run_rows).to_excel(writer, sheet_name="収束の判定", index=False)
        pd.DataFrame(history_rows).to_excel(writer, sheet_name="学習履歴", index=False)
        points.to_excel(writer, sheet_name="テスト点の予測", index=False)
        pd.DataFrame(split_rows).to_excel(writer, sheet_name="データ分割", index=False)
        summary_table(ds).to_excel(writer, sheet_name="Wafer集計", index=False)
        ds.outliers.to_excel(writer, sheet_name="除外した異常値", index=False)
        pd.DataFrame(log_rows).to_excel(writer, sheet_name="前処理ログ", index=False)
        pd.DataFrame(settings_rows).to_excel(writer, sheet_name="設定", index=False)
    (folder / "conditions.json").write_text(
        json.dumps(jsonable({"settings": result.settings, "split": result.split, "normalizer": result.normalizer,
                             "conditions": result.conditions}), ensure_ascii=False, indent=1), encoding="utf-8")
    best = result.summary.loc[result.summary["rmse_mean_nm"].idxmin()]
    info = {"source": STATE.result_source, "best": f"{best['label']} {best['rmse_mean_nm']:.3f} nm", "progress": STATE.progress}
    result_store.save(folder / result_store.FILE_NAME, result, ds, info, jsonable)
    return folder


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")


def main():
    parser = argparse.ArgumentParser(description="Overlay 面内推定 評価アプリのサーバー")
    parser.add_argument("--port", type=int, default=SERVER_PORT)
    parser.add_argument("--open", action="store_true", help="ブラウザで画面を開く")
    args = parser.parse_args()
    import uvicorn

    if args.open:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{SERVER_HOST}:{args.port}/")).start()
    uvicorn.run(app, host=SERVER_HOST, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
