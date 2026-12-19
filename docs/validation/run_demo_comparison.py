"""模擬データでの比較検証を、アプリと同じ手順（読込 → 前処理 → 学習 → 保存）でまとめて実行する。

    .venv/bin/python docs/validation/run_demo_comparison.py                 # 共通する傾向の割合を変えた比較
    .venv/bin/python docs/validation/run_demo_comparison.py --name demo_data_size --shared 0.5 --wafers 2120 \\
        --train-wafers 2000 --curve 60 125 250 500 1000 --pretrain-epochs 200 --epochs 150 --epoch-wafers 400 --batch-size 16

結果はアプリの保存先（results/<日時>/）に入り、アプリの「保存した結果を開く」で表示できる。
まとめの表は docs/validation/<name>.csv などに書き出す。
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
KEEP = ["shared_ratio", "label", "regime", "normalization", "val_rmse_nm", "rmse_mean_nm", "rmse_x_nm", "rmse_y_nm", "improvement_pct", "verdict",
        "diff_low_nm", "diff_high_nm", "wafers_better", "wafers_total", "rmse_seed_sd_nm", "convergence", "train_seconds"]


def post(client: TestClient, path: str, body: dict) -> dict:
    response = client.post(path, json=body)
    if response.status_code != 200:
        raise RuntimeError(f"{path}: {response.json().get('detail')}")
    return response.json()


def run(client: TestClient, args, shared: float) -> dict[str, pd.DataFrame]:
    post(client, "/api/load/demo", {"scenario": "production", "wafers": args.wafers, "shared_ratio": shared, "seed": args.data_seed})
    post(client, "/api/preprocess", {})
    train = {"n_seeds": args.seeds, "curve_counts": args.curve}
    if args.epochs:
        train |= {"epochs": args.epochs, "patience": args.epochs}
    if args.pretrain_epochs:
        train["pretrain_epochs"] = args.pretrain_epochs
    if args.epoch_wafers:
        train["epoch_wafers"] = args.epoch_wafers
    if args.batch_size:
        train["batch_size"] = args.batch_size
    split = {"train_ratio": args.train_wafers / args.wafers, "val_ratio": (args.wafers - args.train_wafers) / 2 / args.wafers} if args.train_wafers else {}
    post(client, "/api/train", {"normalizations": args.norms, "split": split, "regimes": ["pretrain"] + (["scratch"] if shared in args.scratch_at else []), "train": train})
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
    tables = {"": pd.DataFrame(r["summary"]), "_sweep": pd.DataFrame(r["sweep"]), "_weights": pd.DataFrame(r["ensemble_weights"]),
              "_curve": pd.DataFrame(r["curve"]), "_trend": pd.DataFrame(r["curve_trend"]),
              "_norm": pd.DataFrame(r["normalization_trend"])}
    for table in tables.values():
        table.insert(0, "shared_ratio", shared)
    tables[""] = tables[""][KEEP]
    return {k: v for k, v in tables.items() if len(v)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", type=float, nargs="+", default=[0.5, 0.0, 0.9], help="Wafer 間で共通する傾向の割合")
    parser.add_argument("--wafers", type=int, default=150)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=1, help="学習の繰り返し")
    parser.add_argument("--scratch-at", type=float, nargs="*", default=[], help="事前学習なしとも比べる条件")
    parser.add_argument("--curve", type=int, nargs="*", default=[], help="データ量の評価で試す学習 Wafer 数")
    parser.add_argument("--pretrain-epochs", type=int, default=0, help="0 なら標準の設定")
    parser.add_argument("--epochs", type=int, default=0, help="0 なら標準の設定")
    parser.add_argument("--train-wafers", type=int, default=0, help="学習 Wafer 数。残りを検証とテストに半分ずつ使う（0 なら 70%%）")
    parser.add_argument("--epoch-wafers", type=int, default=0, help="0 なら標準の設定")
    parser.add_argument("--batch-size", type=int, default=0, help="0 なら標準の設定")
    parser.add_argument("--norms", nargs="+", default=["global"], help="標準化の方法")
    parser.add_argument("--name", default="demo_comparison", help="まとめの表のファイル名")
    args = parser.parse_args()
    client = TestClient(server.app)
    collected: dict[str, list[pd.DataFrame]] = {}
    for shared in args.shared:
        print(f"共通する傾向の割合 {shared:.0%}", flush=True)
        for suffix, table in run(client, args, shared).items():
            collected.setdefault(suffix, []).append(table)
            # 途中で止めても、終わった分は残す
            pd.concat(collected[suffix]).round(4).to_csv(HERE / f"{args.name}{suffix}.csv", index=False, encoding="utf-8-sig")
        print(collected[""][-1][["label", "rmse_mean_nm", "improvement_pct", "verdict"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
