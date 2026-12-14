"""模擬データで全24条件を比較し、結果を保存する（スライド用）。"""
import sys, time, pickle
from pathlib import Path

import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from ovl_ssl import demo_data, io_loader, experiment, server
from ovl_ssl.preprocess import preprocess
from ovl_ssl.config import ExperimentSettings, PreprocessSettings

# 出力先（既定は docs/slides/_src/out。実データではないが大きいので Git には登録しない）
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
N_WAFERS = 60
table = io_loader.normalize_table(demo_data.generate(N_WAFERS, seed=0))
ds = preprocess(table, PreprocessSettings())
settings = ExperimentSettings.from_dict({
    "representations": ["mark", "shot6", "shotch"],
    "models": ["point_transformer", "unet"],
    "mask_modes": ["shot", "mark"],
    "scan_options": [False, True],
    "split": {"unit": "wafer", "train_ratio": 0.7, "val_ratio": 0.15, "seed": 0},
    "train": {"epochs": 200, "patience": 30, "eval_repeats": 5, "seed": 0},
})
t0 = time.time()
def prog(e):
    if e["type"] == "condition_end":
        m = e["metrics"]
        print(f"[{time.time()-t0:7.0f}s] {e['key']}: X {m['rmse_x_nm']:.3f} Y {m['rmse_y_nm']:.3f} best_ep {e['best_epoch']}", flush=True)
result = experiment.run_experiment(ds, settings, prog)
server.RESULTS_DIR = OUT
folder = server.save_results(result, ds)
with open(OUT / "result.pkl", "wb") as f:
    pickle.dump({"result": result, "dataset": ds}, f)
print("saved", folder, "total", round(time.time() - t0), "s", flush=True)
