"""画面用 API の一連の流れ（読込 → 前処理 → 分割 → 学習 → 結果 → 保存）。"""

import time

from fastapi.testclient import TestClient

from ovl_ssl import server

WAIT_LIMIT_SEC = 120


def test_api_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RESULTS_DIR", tmp_path)
    client = TestClient(server.app)
    assert client.post("/api/preprocess", json={}).status_code == 400      # 読込前はエラー
    r = client.post("/api/load/demo", json={"wafers": 10, "scenario": "production", "shared_ratio": 0.5})
    assert r.status_code == 200 and r.json()["wafers"] == 10
    r = client.post("/api/preprocess", json={"outlier_method": "neighbor_median", "outlier_z": 4})
    assert r.status_code == 200 and r.json()["log"]["wafers_used"] == 10
    wafer = r.json()["summary"][0]["Wafer"]
    assert client.get(f"/api/wafer_map?wafer={wafer}").status_code == 200
    assert client.post("/api/split", json={"unit": "wafer"}).status_code == 200
    spread = client.get("/api/wafer_map?wafer=__std__").json()["dx"]
    assert all(v is None or v >= 0 for v in spread) and any(v is not None for v in spread)
    body = {"models": ["pointmae"], "ensembles": ["ens_weighted"], "gpr": {"variants": ["gpr_interaction"]},
            "train": {"epochs": 2, "pretrain_epochs": 1, "pmae_dim": 24, "pmae_depth": 1, "eval_repeats": 1, "sweep_ratios": [0.5],
                      "curve_counts": [4]}}
    assert client.post("/api/train", json=body).status_code == 200
    started = time.time()
    while client.get("/api/progress").json()["status"] == "running":
        assert time.time() - started < WAIT_LIMIT_SEC
        time.sleep(0.2)
    progress = client.get("/api/progress").json()
    assert progress["status"] == "done", progress["message"]
    res = client.get("/api/results").json()
    assert len(res["summary"]) == 3
    assert {w["hidden_ratio"] for w in res["ensemble_weights"]} == {0.5, 0.7}
    assert {c["train_wafers"] for c in res["curve"]} == {4, res["split"]["train"]} and len(res["curve_trend"]) == 2
    cond = "mark|pointmae|shot|scan|pretrain"
    m = client.get(f"/api/compare_maps?mask_mode=shot&wafer={res['test_wafers'][0]}").json()
    assert {k["key"] for k in m["methods"]} == {"gpr_interaction|shot", cond, "ens_weighted|shot|scan|pretrain"}
    assert len(m["x"]) == len(m["true"][0]) == len(m["methods"][0]["pred"][1]) == len(m["tiles"])
    rms = client.get("/api/rms_maps?mask_mode=shot").json()
    assert all(any(v is not None for v in k["rms"][0]) for k in rms["methods"])
    light = client.get(f"/api/progress?have={cond}").json()
    assert light["conditions"][cond]["history"] is None and progress["conditions"][cond]["history"]
    assert (tmp_path / progress["saved_to"].split("/")[-1].split("\\")[-1] / "results.xlsx").exists()

    # 保存した結果を開き直すと、計算した直後と同じ内容が表示される
    maps = client.get(f"/api/compare_maps?mask_mode=shot&wafer={res['test_wafers'][0]}").json()
    server.STATE.result = None
    server.STATE.reset_progress()
    saved = client.get("/api/saved").json()["results"]
    assert len(saved) == 1 and "模擬データ" in saved[0]["source"]
    assert client.post("/api/saved/open", json={"name": "../" + saved[0]["name"]}).status_code == 400
    assert client.post("/api/saved/open", json={"name": saved[0]["name"]}).status_code == 200
    reopened = client.get("/api/results").json()
    assert reopened == {**res, "saved_to": reopened["saved_to"]}
    assert client.get(f"/api/compare_maps?mask_mode=shot&wafer={res['test_wafers'][0]}").json() == maps
    assert client.get("/api/rms_maps?mask_mode=shot").json() == rms
    again = client.get("/api/progress").json()
    assert again["status"] == "done" and again["conditions"] == progress["conditions"]
    assert client.post("/api/export", json={}).status_code == 200


def test_screen_files_are_revalidated():
    assert TestClient(server.app).get("/app.js").headers["cache-control"] == "no-cache"


def test_bad_settings_are_rejected():
    client = TestClient(server.app)
    client.post("/api/load/demo", json={"wafers": 5})
    client.post("/api/preprocess", json={})
    r = client.post("/api/train", json={"models": ["unknown"]})
    assert r.status_code == 400 and "不明" in r.json()["detail"]


def test_excel_round_trip(tmp_path, monkeypatch):
    """Excel に保存した模擬データを、シート名を指定して読み直せる。"""
    monkeypatch.setattr(server, "RESULTS_DIR", tmp_path / "results")
    client = TestClient(server.app)
    path = client.post("/api/demo_excel", json={"wafers": 4}).json()["saved_to"]
    with open(path, "rb") as f:
        content = f.read()
    r = client.post("/api/load/excel", files={"file": ("sample.xlsx", content)}, data={"sheet": "Sheet1"})
    assert r.status_code == 200 and r.json()["wafers"] == 4
    r = client.post("/api/load/excel", files={"file": ("sample.xlsx", content)}, data={"sheet": "ない"})
    assert r.status_code == 400


def test_odbc_needs_a_known_source(monkeypatch):
    monkeypatch.delenv("OVL_ODBC_CONN", raising=False)
    client = TestClient(server.app)
    r = client.post("/api/load/odbc", json={"sql": "SELECT 1"})
    assert r.status_code == 400 and "OVL_ODBC_CONN" in r.json()["detail"]
    r = client.post("/api/load/odbc", json={"sql": "SELECT 1", "dsn": "x;UID=sa"})
    assert r.status_code == 400 and "見つかりません" in r.json()["detail"]
