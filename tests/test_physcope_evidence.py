"""Evidence-integrity checks for the PhyScope API.

These cover the failure modes that a green health check and a 200 response would hide: a checkpoint
that differs from the frozen manifest, an edited run record, and a bundle that cannot be reproduced.
"""
import hashlib
import io
import json
import zipfile

from fastapi.testclient import TestClient

from app.backend import main

REQUEST = {"regime": "R2", "model_id": "R2-M2-s11", "split": "test", "sample_index": 0, "horizon": 10}


def _client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "RUNS", tmp_path)
    return TestClient(main.app)


def test_health_reports_frozen_evidence(tmp_path, monkeypatch):
    health = _client(tmp_path, monkeypatch).get("/api/health").json()
    assert health["status"] == "ok" and health["problems"] == []
    assert health["frozen_checkpoints"] == 60 and health["models_available"] == 60
    assert health["runs_dir_writable"] is True


def test_every_registered_model_matches_the_frozen_manifest(tmp_path, monkeypatch):
    models = _client(tmp_path, monkeypatch).get("/api/models").json()["models"]
    assert len(models) == 60 and all(m["matches_frozen_manifest"] for m in models)


def test_run_carries_provenance_and_verified_flags(tmp_path, monkeypatch):
    run = _client(tmp_path, monkeypatch).post("/api/runs", json=REQUEST).json()
    assert run["execution"] == "synchronous_completed_run"
    assert run["provenance"]["prediction"]["kind"] == "trained_model_inference"
    assert run["provenance"]["reference"]["kind"] == "numerical_simulation"
    v = run["verification"]
    assert v["checkpoint_matches_frozen_manifest"] and v["dataset_state_matches_frozen_manifest"]
    assert v["expected_checkpoint_sha256"] == run["metadata"]["checkpoint_sha256"]
    assert run["reproduce"]["body"] == run["request"] == REQUEST
    codes = [e["code"] for e in run["events"]]
    assert codes.index("DATASET_VERIFIED") < codes.index("CHECKPOINT_VERIFIED") < codes.index("RUN_PERSISTED")


def test_checkpoint_not_matching_manifest_is_refused(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    frozen = json.loads(main.CHECKPOINT_MANIFEST.read_text())
    for entry in frozen["checkpoints"]:
        if entry["path"] == "results/R2/M2/seed_11/model.pt":
            entry["sha256"] = "0" * 64
    altered = tmp_path / "altered_manifest.json"
    altered.write_text(json.dumps(frozen))
    monkeypatch.setattr(main, "CHECKPOINT_MANIFEST", altered)
    response = client.post("/api/runs", json=REQUEST)
    assert response.status_code == 409 and "frozen manifest" in response.json()["detail"]
    assert [p.name for p in tmp_path.glob("*.json")] == ["altered_manifest.json"]  # no run was saved


def test_dataset_not_matching_manifest_is_refused(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    data = json.loads(main.DATASET_MANIFEST.read_text())
    data["regimes"]["R2"]["test"]["state_sha256"] = "f" * 64
    altered = tmp_path / "altered_data_manifest.json"
    altered.write_text(json.dumps(data))
    monkeypatch.setattr(main, "DATASET_MANIFEST", altered)
    assert client.post("/api/runs", json=REQUEST).status_code == 409


def test_verify_recomputes_the_run(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    run = client.post("/api/runs", json=REQUEST).json()
    report = client.get(f"/api/runs/{run['run_id']}/verify").json()
    assert report["status"] == "verified" and report["sealed"] is True
    assert report["max_abs_trajectory_difference"] <= main.REPRODUCTION_TOLERANCE
    assert {c["name"] for c in report["checks"]} >= {"record_seal", "trajectory_reproduced", "metrics_reproduced",
                                                      "checkpoint_matches_frozen_manifest"}
    assert all(c["ok"] for c in report["checks"])


def test_edited_run_record_is_rejected(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    run = client.post("/api/runs", json=REQUEST).json()
    path = tmp_path / f"{run['run_id']}.json"
    stored = json.loads(path.read_text())
    stored["metrics"]["position_rmse"] = 0.0  # a flattering edit
    path.write_text(json.dumps(stored))
    for suffix in ("", "/metrics", "/verify", "/bundle"):
        assert client.get(f"/api/runs/{run['run_id']}{suffix}").status_code == 409, suffix


def test_legacy_unsealed_record_is_readable_and_reverified(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    run = client.post("/api/runs", json=REQUEST).json()
    path = tmp_path / f"{run['run_id']}.json"
    stored = json.loads(path.read_text())
    del stored["record_sha256"]
    path.write_text(json.dumps(stored))
    assert client.get(f"/api/runs/{run['run_id']}").status_code == 200
    report = client.get(f"/api/runs/{run['run_id']}/verify").json()
    assert report["sealed"] is False and report["status"] == "verified"


def test_legacy_record_with_falsified_trajectory_fails_reproduction(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    run = client.post("/api/runs", json=REQUEST).json()
    path = tmp_path / f"{run['run_id']}.json"
    stored = json.loads(path.read_text())
    del stored["record_sha256"]
    stored["trajectory"]["prediction"]["position"][3][0] += 0.01
    path.write_text(json.dumps(stored))
    report = client.get(f"/api/runs/{run['run_id']}/verify").json()
    assert report["status"] == "failed"
    assert not next(c for c in report["checks"] if c["name"] == "trajectory_reproduced")["ok"]


def test_bundle_contents_hash_and_reproduction_request(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    run = client.post("/api/runs", json=REQUEST).json()
    response = client.get(f"/api/runs/{run['run_id']}/bundle")
    assert response.status_code == 200 and response.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(response.content))
    assert sorted(z.namelist()) == ["REPRODUCE.txt", "SHA256SUMS", "run.json", "verification.json"]
    assert z.read("run.json") == (tmp_path / f"{run['run_id']}.json").read_bytes()
    for line in z.read("SHA256SUMS").decode().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256(z.read(name)).hexdigest() == digest
    assert json.loads(z.read("verification.json"))["status"] == "verified"
    assert json.dumps(REQUEST["model_id"]) in z.read("REPRODUCE.txt").decode()


def test_original_study_reports_seeds_and_frozen_hash(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    study = client.get("/api/research/original/R2").json()
    assert [m["model"] for m in study["models"]] == ["M0", "M1", "M2", "M3", "M4"]
    assert all(len(m["seeds"]) == 3 for m in study["models"])
    assert study["models"][1]["mean_k_estimate"] is None  # M1 has no known-physics stiffness
    assert study["generator"]["projected_stiffness"] and study["generator"]["cubic_beta"] == 0.25
    assert study["provenance"]["evaluation_sha256"] == study["provenance"]["frozen_manifest_evaluation_sha256"]
    assert client.get("/api/research/original/R9").status_code == 404
    r3 = client.get("/api/research/original/R3").json()
    assert r3["generator"]["effective_linear_k"] == 1.3 and r3["generator"]["projected_stiffness"] is None
