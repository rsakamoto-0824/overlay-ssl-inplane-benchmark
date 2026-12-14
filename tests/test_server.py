"""画面用 API の一連の流れ（読込 → 前処理 → 分割 → 学習 → 結果 → 保存）。"""

import time

from fastapi.testclient import TestClient

from ovl_ssl import server

WAIT_LIMIT_SEC = 120


def test_api_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RESULTS_DIR", tmp_path)
    client = TestClient(server.app)
    assert client.post("/api/preprocess", json={}).status_code == 400      # 読込前はエラー
    r = client.post("/api/load/demo", json={"wafers": 10})
    assert r.status_code == 200 and r.json()["wafers"] == 10
    r = client.post("/api/preprocess", json={"outlier_method": "neighbor_median", "outlier_z": 4})
    assert r.status_code == 200 and r.json()["log"]["wafers_used"] == 10
    wafer = r.json()["summary"][0]["Wafer"]
    assert client.get(f"/api/wafer_map?wafer={wafer}").status_code == 200
    assert client.post("/api/split", json={"unit": "wafer"}).status_code == 200
    body = {"representations": ["shotch"], "models": ["point_transformer"], "mask_modes": ["shot"],
            "scan_options": [False], "train": {"epochs": 2, "hidden_dim": 16, "pt_blocks": 1, "eval_repeats": 1}}
    assert client.post("/api/train", json=body).status_code == 200
    started = time.time()
    while client.get("/api/progress").json()["status"] == "running":
        assert time.time() - started < WAIT_LIMIT_SEC
        time.sleep(0.2)
    progress = client.get("/api/progress").json()
    assert progress["status"] == "done", progress["message"]
    res = client.get("/api/results").json()
    assert len(res["summary"]) == 2
    cond = "shotch|point_transformer|shot|noscan"
    m = client.get(f"/api/result_map?condition={cond}&wafer={res['test_wafers'][0]}").json()
    assert len(m["x"]) == len(m["pred_dx"])
    assert (tmp_path / progress["saved_to"].split("/")[-1].split("\\")[-1] / "results.xlsx").exists()


def test_bad_settings_are_rejected():
    client = TestClient(server.app)
    client.post("/api/load/demo", json={"wafers": 5})
    client.post("/api/preprocess", json={})
    r = client.post("/api/train", json={"models": ["unknown"]})
    assert r.status_code == 400 and "不明" in r.json()["detail"]
