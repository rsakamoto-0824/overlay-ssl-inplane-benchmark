"""画面（web/）と計算をつなぐローカルサーバー（127.0.0.1 のみで待ち受け）。

起動: python -m ovl_ssl.server [--port 8765] [--open]
Tauri 版はこのサーバーを子プロセスとして起動し、画面に表示する。
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import demo_data, experiment, io_loader
from .config import (
    MASK_MODES, MODELS, REPRESENTATIONS, RESULTS_DIR, SERVER_HOST, SERVER_PORT, SHOT_PARAM_NAMES,
    ExperimentSettings, PreprocessSettings, SplitSettings,
)
from .preprocess import WaferDataset, preprocess, summary_table
from .split import split_table, split_wafers

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
MAX_OUTLIER_ROWS = 2000
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
EXCEL_POINT_REPEAT = 0          # Excel にはテスト点の最初の隠し方だけを書く（行数制限のため）


class AppState:
    """1人で使うデスクトップアプリなので、状態はプロセス内に1つだけ持つ。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.table: pd.DataFrame | None = None
        self.source = ""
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
app = FastAPI(title="Overlay 面内推定 自己教師あり学習 評価")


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
               "defaults": ExperimentSettings().to_dict(), "shot_params": SHOT_PARAM_NAMES})


# ---------- 1. 読み込み ----------
@app.post("/api/load/excel")
async def load_excel(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        fail("ファイルが大きすぎます（200 MB まで）。")
    if not (file.filename or "").lower().endswith((".xlsx", ".xlsm", ".xls")):
        fail("Excel ファイル（.xlsx）を選んでください。")
    try:
        table = io_loader.load_excel(content)
    except Exception as exc:  # 読み込みエラーは画面に表示する
        fail(f"Excel を読めませんでした: {exc}")
    return _loaded(table, f"Excel: {file.filename}")


@app.post("/api/load/odbc")
def load_odbc(body: dict):
    try:
        table = io_loader.load_odbc(body.get("sql", ""))
    except Exception as exc:
        fail(f"ODBC で取得できませんでした: {exc}")
    return _loaded(table, "ODBC")


@app.post("/api/load/demo")
def load_demo(body: dict):
    n = int(body.get("wafers", 60))
    if not 3 <= n <= 500:
        fail("模擬データの Wafer 数は 3〜500 にしてください。")
    table = io_loader.normalize_table(demo_data.generate(n, seed=int(body.get("seed", 0))))
    return _loaded(table, f"模擬データ（{n}枚）")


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
    return {"shot_xy": ds.shot_xy, "mark_uv": ds.mark_uv, "shot_no": ds.shot_no}


@app.get("/api/wafer_map")
def wafer_map(wafer: str):
    ds = require_dataset()
    hits = np.nonzero(ds.wafers["Wafer"].to_numpy() == wafer)[0]
    if len(hits) == 0:
        fail(f"Wafer が見つかりません: {wafer}")
    w = int(hits[0])
    xy = ds.mark_xy.reshape(-1, 2)
    vals = ds.values[w].reshape(-1, 2)
    outliers = ds.outliers[ds.outliers["Wafer"] == wafer]
    return ok({"wafer": wafer, "x": xy[:, 0], "y": xy[:, 1], "dx": vals[:, 0], "dy": vals[:, 1],
               "direction": np.repeat(ds.direction[w], ds.mark_uv.shape[0]), "outliers": outliers})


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
    STATE.thread = threading.Thread(target=_train_worker, args=(ds, settings), daemon=True)
    STATE.thread.start()
    return ok({"status": "running"})


def _on_progress(event: dict):
    p = STATE.progress
    with STATE.lock:
        kind = event["type"]
        if kind == "start":
            p.update(n_conditions=event["n_conditions"], split=event["split"], normalizer=event["normalizer"])
        elif kind == "condition_start":
            p["current"] = event["key"]
            p["order"].append(event["key"])
            p["conditions"][event["key"]] = {"label": event["label"], "status": "running",
                                             "parameters": event["parameters"], "history": [], "metrics": None}
        elif kind == "epoch":
            rec = {k: v for k, v in event.items() if k not in ("type", "key")}
            p["conditions"][event["key"]]["history"].append(rec)
        elif kind == "condition_end":
            c = p["conditions"][event["key"]]
            c.update(status="done", metrics=event["metrics"], best_epoch=event["best_epoch"])


def _train_worker(ds: WaferDataset, settings: ExperimentSettings):
    try:
        result = experiment.run_experiment(ds, settings, _on_progress, STATE.stop_event)
        with STATE.lock:
            STATE.result, STATE.result_dataset = result, ds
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
        STATE.progress["finished_at"] = time.time()


@app.get("/api/progress")
def progress():
    with STATE.lock:
        snapshot = json.loads(json.dumps(jsonable(STATE.progress)))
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


@app.get("/api/results")
def results():
    r = require_result()
    histories = {c["key"]: c["history"] for c in r.conditions}
    return ok({"summary": r.summary, "per_wafer": r.per_wafer, "split": r.split, "normalizer": r.normalizer,
               "histories": histories, "test_wafers": r.split["test"], "settings": r.settings,
               "saved_to": STATE.progress.get("saved_to")})


@app.get("/api/result_map")
def result_map(condition: str, wafer: str):
    r = require_result()
    ds = STATE.result_dataset
    if condition not in r.maps:
        fail(f"条件が見つかりません: {condition}")
    if wafer not in r.split["test"]:
        fail(f"テスト Wafer ではありません: {wafer}")
    w_test = r.split["test"].index(wafer)
    w_all = int(np.nonzero(ds.wafers["Wafer"].to_numpy() == wafer)[0][0])
    m = r.maps[condition]
    xy = ds.mark_xy.reshape(-1, 2)
    truth = ds.values[w_all].reshape(-1, 2)
    pred = m["pred"][w_test].reshape(-1, 2)
    hidden = m["hidden"][w_test].reshape(-1, 2).any(axis=1)
    return ok({"x": xy[:, 0], "y": xy[:, 1], "true_dx": truth[:, 0], "true_dy": truth[:, 1],
               "pred_dx": pred[:, 0], "pred_dy": pred[:, 1], "hidden": hidden})


@app.post("/api/export")
def export():
    r = require_result()
    path = save_results(r, STATE.result_dataset)
    return ok({"saved_to": str(path)})


@app.get("/api/download")
def download():
    saved = STATE.progress.get("saved_to")
    if not saved:
        fail("保存済みの結果がありません。")
    return FileResponse(Path(saved) / "results.xlsx", filename="results.xlsx")


def save_results(result: experiment.ExperimentResult, ds: WaferDataset) -> Path:
    """結果を results/<日時>/ に保存（Excel・JSON）。"""
    folder = RESULTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    history_rows = [{"condition": c["key"], "label": c["label"], **h} for c in result.conditions for h in c["history"]]
    settings_rows = [{"key": k, "value": json.dumps(v, ensure_ascii=False)} for k, v in result.settings.items()]
    log_rows = [{"key": k, "value": json.dumps(jsonable(v), ensure_ascii=False)} for k, v in ds.log.items()]
    points = result.points
    if not points.empty:
        points = points[points["repeat"] == EXCEL_POINT_REPEAT]
    split_rows = [{"split": k, "Wafer": w} for k, ws in result.split.items() for w in ws]
    with pd.ExcelWriter(folder / "results.xlsx") as writer:
        result.summary.to_excel(writer, sheet_name="評価サマリ", index=False)
        result.per_wafer.to_excel(writer, sheet_name="Wafer別RMSE", index=False)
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
