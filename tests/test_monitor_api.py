"""Monitor API: label-free audit, stream monitor and telemetry, checked against the frozen checkpoints."""
import pytest
from fastapi.testclient import TestClient

from app.backend import main, monitor


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)


def test_audit_scores_every_hybrid_without_false_flags(client):
    j = client.get("/api/monitor/audit").json()
    s = j["summary"]
    assert s["models"] == 60 and s["hybrids_with_k_and_residual"] == 36
    assert s["false_flags"] == 0
    assert s["true_flags"] + s["missed"] == s["reported_wrong"]
    assert s["effective_wrong"] == 0, "total stiffness is right even where the reported k is wrong"
    assert all(r["matches_frozen_manifest"] for r in j["rows"])
    plain = [r for r in j["rows"] if r["variant"] == "M2" and r["regime"] in ("R0", "R1", "R2")]
    assert len(plain) == 9 and all(r["flagged"] and r["reported_wrong"] for r in plain)


def test_audit_is_label_free_and_physics_only_models_are_not_flagged(client):
    rows = client.get("/api/monitor/audit").json()["rows"]
    for r in rows:
        if r["variant"] == "M0":
            assert r["residual_slope"] == 0 and not r["flagged"]
        assert abs(r["k_eff"] - (r["reported_k"] or 0) - r["residual_slope"]) < 1e-5


def test_stream_alarm_limit_comes_from_validation_and_healthy_data_stays_quiet(client):
    j = client.get("/api/monitor/stream", params={"model_id": "R2-M2-s11", "shift_split": "ood_energy", "n": 20}).json()
    b, s = j["baseline"], j["summary"]
    assert b["split"] == "val" and b["alarm_z"] == monitor.ALARM_Z
    assert abs(b["limit_one_step_rmse"] - 10 ** (b["log10_mean"] + b["alarm_z"] * b["log10_sd"])) < 1e-12
    assert s["false_alarms"] == 0 and s["detections"] > 0
    assert s["shifted_forecast_rmse_50"] > 5 * s["healthy_forecast_rmse_50"]
    assert [p["split"] for p in j["points"]] == ["test"] * 20 + ["ood_energy"] * 20
    assert all(p["alarm"] == (p["z"] > monitor.ALARM_Z) for p in j["points"])


def test_stream_rejects_bad_inputs(client):
    assert client.get("/api/monitor/stream", params={"model_id": "../x"}).status_code == 422
    assert client.get("/api/monitor/stream", params={"model_id": "R2-M2-s11", "shift_split": "train"}).status_code == 422
    assert client.get("/api/monitor/stream", params={"model_id": "R2-M2-s99"}).status_code == 422


def test_telemetry_counts_calls_and_does_not_count_itself(client):
    before = client.get("/api/monitor/telemetry").json()
    client.get("/api/health")
    client.get("/api/monitor/telemetry")
    after = client.get("/api/monitor/telemetry").json()
    assert after["total_requests"] == before["total_requests"] + 1
    row = next(r for r in after["routes"] if r["route"] == "/api/health")
    assert row["count"] >= 1 and row["p50_ms"] is not None and row["errors"] == 0
    assert not any("telemetry" in r["route"] for r in after["routes"])
    assert 0 <= after["error_rate"] <= 1


def test_telemetry_records_server_errors_separately():
    t = monitor.Telemetry()
    t.record("/x", "GET", 200, 5.0)
    t.record("/x", "GET", 500, 9.0)
    t.record("/x", "GET", 404, 1.0)
    snap = t.snapshot()
    assert snap["total_requests"] == 3 and snap["server_errors"] == 1
    assert snap["routes"][0]["errors"] == 1 and snap["routes"][0]["max_ms"] == 9.0
