"""Contract and numerical provenance checks for real PhyScope API runs."""
from fastapi.testclient import TestClient

from app.backend import main


def test_real_run_and_saved_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "RUNS", tmp_path)
    client = TestClient(main.app)
    assert client.get("/api/health").json()["models_available"] == 60
    assert len(client.get("/api/models").json()["models"]) == 60
    response = client.post("/api/runs", json={"regime": "R2", "model_id": "R2-M2-s11",
                                               "split": "test", "sample_index": 0, "horizon": 10})
    assert response.status_code == 200, response.text
    run = response.json()
    assert run["metrics"]["reference_parity_max_abs"] < 2e-5
    assert run["metrics"]["position_rmse"] >= 0
    assert run["metrics"]["fitted_k"] > 0
    assert len(run["trajectory"]["time"]) == 11
    assert len(run["trajectory"]["forces"]["known"]) == 11
    assert len(run["metadata"]["checkpoint_sha256"]) == 64
    saved = client.get(f"/api/runs/{run['run_id']}").json()
    assert saved == run
    assert client.get(f"/api/runs/{run['run_id']}/metrics").json() == run["metrics"]
    assert client.get(f"/api/runs/{run['run_id']}/artifacts").json()["artifacts"][0]["sha256"]
    assert run["events"][-1]["code"] == "RUN_PERSISTED"


def test_rejected_inputs_and_regime_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "RUNS", tmp_path)
    client = TestClient(main.app)
    assert client.post("/api/runs", json={"model_id": "../../unsafe"}).status_code == 422
    assert client.post("/api/runs", json={"regime": "R0", "model_id": "R2-M2-s11"}).status_code == 422
    assert client.post("/api/runs", json={"regime": "R2", "model_id": "R2-M2-s11", "sample_index": 999}).status_code == 422
    assert client.get("/api/runs/not-a-run").status_code == 404
