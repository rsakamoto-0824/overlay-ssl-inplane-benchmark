"""配布版の動作確認：実行ファイルを起動し、読込 → 前処理 → 学習 → 結果 → 保存 を API で通す（模擬データ）。

使い方: python packaging/check_app.py --exe dist/ovl-ssl-server/ovl-ssl-server.exe
        python packaging/check_app.py --port 8765        （起動済みのアプリを確かめる）
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CHECK_PORT = 8799
START_LIMIT_SEC = 180
TRAIN_LIMIT_SEC = 600
SMALL_TRAIN = {"pretrain_epochs": 2, "epochs": 3, "eval_repeats": 1, "sweep_ratios": [0.5], "pt_blocks": 1}


def call(port: int, path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def wait_until_ready(port: int) -> None:
    started = time.time()
    while True:
        try:
            call(port, "/api/options")
            print(f"起動しました（{time.time() - started:.1f} 秒）")
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if time.time() - started > START_LIMIT_SEC:
                raise SystemExit("時間内に起動しませんでした。")
            time.sleep(0.5)


def check(port: int) -> None:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=30) as page:
        assert "面内推定" in page.read().decode("utf-8"), "画面の HTML が返りません"
    options = call(port, "/api/options")
    assert not options["odbc"]["error"], f"ODBC が使えません: {options['odbc']['error']}"
    print("ODBC データソース:", options["odbc"]["sources"])
    print("読込:", call(port, "/api/load/demo", {"wafers": 12})["rows"], "行")
    assert Path(call(port, "/api/demo_excel", {"wafers": 3})["saved_to"]).exists()
    call(port, "/api/preprocess", {})
    call(port, "/api/train", {"models": list(options["models"]), "normalizations": ["global", "wafer"],
                             "train": {**SMALL_TRAIN, "curve_counts": [5]}})
    started = time.time()
    while (progress := call(port, "/api/progress"))["status"] == "running":
        if time.time() - started > TRAIN_LIMIT_SEC:
            raise SystemExit("学習が時間内に終わりませんでした。")
        time.sleep(1)
    assert progress["status"] == "done", progress["message"]
    result = call(port, "/api/results")
    for row in result["summary"]:
        print(f"  {row['label']}: RMSE {row['rmse_mean_nm']:.3f} nm（{row['convergence']}）")
    assert (Path(result["saved_to"]) / "results.xlsx").exists(), "Excel が保存されていません"
    print("確認できました。保存先:", result["saved_to"])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--port", type=int, default=CHECK_PORT)
    args = parser.parse_args()
    process = subprocess.Popen([str(args.exe.resolve()), "--port", str(args.port)]) if args.exe else None
    try:
        wait_until_ready(args.port)
        check(args.port)
    finally:
        if process:
            process.terminate()


if __name__ == "__main__":
    main()
