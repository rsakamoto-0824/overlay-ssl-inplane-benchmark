"""模擬データでの比較検証を、アプリと同じ手順（読込 → 前処理 → 学習 → 保存）でまとめて実行する。

    .venv/bin/python docs/validation/run_demo_comparison.py --shared 0.5 0 0.9 --scratch-at 0.5

結果はアプリの保存先（results/<日時>/）に入り、アプリの「保存した結果を開く」で表示できる。
まとめの表は docs/validation/demo_comparison.csv に書き出す。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from ovl_ssl import server  # noqa: E402

POLL_SEC = 5
KEEP = ["shared_ratio", "label", "regime", "rmse_mean_nm", "rmse_x_nm", "rmse_y_nm", "improvement_pct", "verdict",
        "diff_low_nm", "diff_high_nm", "wafers_better", "wafers_total", "rmse_seed_sd_nm", "convergence", "train_seconds"]


def post(client: TestClient, path: str, body: dict) -> dict:
    response = client.post(path, json=body)
    if response.status_code != 200:
        raise RuntimeError(f"{path}: {response.json().get('detail')}")
    return response.json()


def run(client: TestClient, args, shared: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    post(client, "/api/load/demo", {"scenario": "production", "wafers": args.wafers, "shared_ratio": shared, "seed": args.data_seed})
    post(client, "/api/preprocess", {})
    post(client, "/api/train", {"regimes": ["pretrain"] + (["scratch"] if shared in args.scratch_at else []), "train": {"n_seeds": args.seeds}})
    printed: set[str] = set()
    while True:
        p = client.get("/api/progress").json()
        for key in p["order"]:
            c = p["conditions"][key]
            if c["status"] == "done" and key not in printed:
                printed.add(key)
                print(f"  {c['label']}: {c['convergence']['status']} {c['seconds']:.0f} 秒", flush=True)
        if p["status"] != "running":
            break
        time.sleep(POLL_SEC)
    if p["status"] != "done":
        raise RuntimeError(p["message"])
    r = client.get("/api/results").json()
    print(f"  保存先 {r['saved_to']}", flush=True)
    summary, sweep = pd.DataFrame(r["summary"]), pd.DataFrame(r["sweep"])
    summary.insert(0, "shared_ratio", shared)
    sweep.insert(0, "shared_ratio", shared)
    return summary, sweep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", type=float, nargs="+", default=[0.5, 0.0, 0.9], help="Wafer 間で共通する傾向の割合")
    parser.add_argument("--wafers", type=int, default=150)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=1, help="学習の繰り返し")
    parser.add_argument("--scratch-at", type=float, nargs="*", default=[0.5], help="事前学習なしとも比べる条件")
    args = parser.parse_args()
    client = TestClient(server.app)
    summaries, sweeps = [], []
    for shared in args.shared:
        print(f"共通する傾向の割合 {shared:.0%}", flush=True)
        summary, sweep = run(client, args, shared)
        print(summary[["label", "rmse_mean_nm", "improvement_pct", "verdict"]].to_string(index=False), flush=True)
        summaries.append(summary[KEEP])
        sweeps.append(sweep)
        # 途中で止めても、終わった分は残す
        pd.concat(summaries).round(4).to_csv(HERE / "demo_comparison.csv", index=False, encoding="utf-8-sig")
        pd.concat(sweeps).round(4).to_csv(HERE / "demo_comparison_sweep.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
