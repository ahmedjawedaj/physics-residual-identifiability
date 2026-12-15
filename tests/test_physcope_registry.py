"""Durable registry, corruption rejection and server-sent events for the PhyScope API."""
import json
import shutil
import sqlite3
import uuid

import pytest
from fastapi.testclient import TestClient

from app.backend import main, registry

REQUEST = {"regime": "R2", "model_id": "R2-M2-s11", "split": "test", "sample_index": 0, "horizon": 10}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "RUNS", tmp_path)
    return TestClient(main.app)


def parse_sse(text):
    out = []
    for block in text.strip().split("\n\n"):
        if block.startswith(":"):
            continue
        item = {}
        for line in block.splitlines():
            key, _, value = line.partition(": ")
            item[key] = value
        out.append({"id": item.get("id"), "event": item["event"], "data": json.loads(item["data"])})
    return out


# ---------- migrations ----------
def test_fresh_database_reaches_the_current_schema(tmp_path):
    c = registry.connect(tmp_path)
    assert c.execute("PRAGMA user_version").fetchone()[0] == registry.SCHEMA_VERSION == 3
    cols = {r["name"] for r in c.execute("PRAGMA table_info(runs)")}
    assert {"position_rmse", "fitted_k", "seed"} <= cols
    assert c.execute("SELECT name FROM sqlite_master WHERE name='integrity_log'").fetchone()


def test_old_database_upgrades_in_place_and_keeps_its_rows(tmp_path):
    db = sqlite3.connect(tmp_path / registry.DB_NAME, isolation_level=None)
    for stmt in registry.MIGRATIONS[1]:
        db.execute(stmt)
    db.execute("PRAGMA user_version = 1")
    db.execute("INSERT INTO runs VALUES ('x','2026-01-01T00:00:00+00:00','R2','R2-M2-s11','test',0,10,'sealed_ok','h','f',5,'2026-01-01')")
    db.close()
    c = registry.connect(tmp_path)
    assert c.execute("PRAGMA user_version").fetchone()[0] == 3
    row = c.execute("SELECT * FROM runs").fetchone()
    assert row["run_id"] == "x" and row["position_rmse"] is None
    registry.migrate(c)  # idempotent
    assert c.execute("PRAGMA user_version").fetchone()[0] == 3


def test_a_newer_database_is_refused(tmp_path):
    db = sqlite3.connect(tmp_path / registry.DB_NAME)
    db.execute("PRAGMA user_version = 99")
    db.close()
    with pytest.raises(registry.RegistryError, match="newer"):
        registry.connect(tmp_path)


def test_failed_migration_rolls_back(tmp_path, monkeypatch):
    broken = dict(registry.MIGRATIONS)
    broken[2] = ["ALTER TABLE runs ADD COLUMN ok_col REAL", "THIS IS NOT SQL"]
    monkeypatch.setattr(registry, "MIGRATIONS", broken)
    with pytest.raises(sqlite3.Error):
        registry.connect(tmp_path)
    db = sqlite3.connect(tmp_path / registry.DB_NAME)
    assert db.execute("PRAGMA user_version").fetchone()[0] == 1
    assert "ok_col" not in {r[1] for r in db.execute("PRAGMA table_info(runs)")}


# ---------- registry through the API ----------
def test_runs_are_indexed_filtered_and_paginated(client, tmp_path):
    ids = [client.post("/api/runs", json={**REQUEST, "sample_index": i}).json()["run_id"] for i in range(3)]
    listing = client.get("/api/registry/runs").json()
    assert listing["total"] == 3 and {r["run_id"] for r in listing["runs"]} == set(ids)
    assert all(r["status"] == "sealed_ok" and r["position_rmse"] > 0 for r in listing["runs"])
    first = client.get("/api/registry/runs?limit=2").json()
    assert len(first["runs"]) == 2 and first["next_cursor"]
    second = client.get("/api/registry/runs", params={"limit": 2, "cursor": first["next_cursor"]}).json()
    assert len(second["runs"]) == 1 and second["next_cursor"] is None
    assert {r["run_id"] for r in first["runs"] + second["runs"]} == set(ids)
    assert client.get("/api/registry/runs?regime=R1").json()["runs"] == []
    assert client.get("/api/registry/runs?cursor=nonsense").status_code == 400


def test_clean_registry_passes_integrity(client):
    client.post("/api/runs", json=REQUEST)
    report = client.get("/api/registry/integrity").json()
    assert report["ok"] and report["problems"] == [] and report["indexed"] == 1 == report["files_on_disk"]


def test_edited_record_is_rejected_and_flagged(client, tmp_path):
    run_id = client.post("/api/runs", json=REQUEST).json()["run_id"]
    path = tmp_path / f"{run_id}.json"
    record = json.loads(path.read_text())
    record["metrics"]["position_rmse"] *= 0.5
    path.write_text(json.dumps(record))
    assert client.get(f"/api/runs/{run_id}").status_code == 409
    assert client.get(f"/api/runs/{run_id}/trajectory").status_code == 409
    assert client.get(f"/api/runs/{run_id}/stream").status_code == 409
    problems = {p["problem"] for p in client.get("/api/registry/integrity").json()["problems"] if p["run_id"] == run_id}
    assert {"file_changed_since_indexed", "seal_failed"} <= problems
    rebuilt = client.post("/api/registry/rebuild").json()
    assert rebuilt["by_status"] == {"seal_failed": 1}
    assert client.get("/api/registry/runs?status=seal_failed").json()["total"] == 1


def test_missing_truncated_and_unindexed_files_are_reported(client, tmp_path):
    a = client.post("/api/runs", json=REQUEST).json()["run_id"]
    b = client.post("/api/runs", json={**REQUEST, "sample_index": 1}).json()["run_id"]
    (tmp_path / f"{a}.json").unlink()
    raw = (tmp_path / f"{b}.json").read_bytes()
    (tmp_path / f"{b}.json").write_bytes(raw[: len(raw) // 2])
    stray = uuid.uuid4().hex
    shutil.copy(next(tmp_path.glob("*.json")), tmp_path / f"{stray}.json")  # a truncated file under a new id
    report = client.get("/api/registry/integrity").json()
    kinds = {(p["run_id"], p["problem"]) for p in report["problems"]}
    assert (a, "file_missing") in kinds and (b, "file_changed_since_indexed") in kinds and (b, "file_not_valid_json") in kinds
    assert (stray, "not_indexed") in kinds and not report["ok"]
    rebuilt = client.post("/api/registry/rebuild").json()
    assert sorted(rebuilt["unreadable_files"]) == sorted([f"{b}.json", f"{stray}.json"]) and rebuilt["indexed"] == 0


def test_index_failure_never_blocks_a_run(client, tmp_path, monkeypatch):
    real_index = registry.index_file
    monkeypatch.setattr(registry, "index_file", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
    run = client.post("/api/runs", json=REQUEST)
    assert run.status_code == 200 and (tmp_path / f"{run.json()['run_id']}.json").is_file()
    assert not client.get("/api/registry/integrity").json()["ok"]  # the file exists but is not indexed
    monkeypatch.setattr(registry, "index_file", real_index)
    assert client.post("/api/registry/rebuild").json()["indexed"] == 1


# ---------- server-sent events ----------
def test_replay_streams_the_stored_events_in_order(client):
    run = client.post("/api/runs", json=REQUEST).json()
    r = client.get(f"/api/runs/{run['run_id']}/stream")
    assert r.headers["content-type"].startswith("text/event-stream")
    items = parse_sse(r.text)
    progress = [i for i in items if i["event"] == "progress"]
    assert [i["data"] for i in progress] == run["events"]
    assert [int(i["id"]) for i in progress] == list(range(1, len(run["events"]) + 1))
    assert items[-1]["event"] == "done" and items[-1]["data"]["record_sha256"] == run["record_sha256"]


def test_replay_resumes_after_last_event_id(client):
    run = client.post("/api/runs", json=REQUEST).json()
    n = len(run["events"])
    items = parse_sse(client.get(f"/api/runs/{run['run_id']}/stream", headers={"Last-Event-ID": "3"}).text)
    assert [int(i["id"]) for i in items if i["event"] == "progress"] == list(range(4, n + 1))
    assert parse_sse(client.get(f"/api/runs/{run['run_id']}/stream", params={"after": n}).text)[0]["event"] == "done"
    assert client.get(f"/api/runs/{run['run_id']}/stream", headers={"Last-Event-ID": "abc"}).status_code == 400
    assert client.get(f"/api/runs/{uuid.uuid4().hex}/stream").status_code == 404


def test_live_stream_emits_each_stage_then_the_sealed_result(client, tmp_path):
    r = client.post("/api/runs/stream", json=REQUEST)
    items = parse_sse(r.text)
    codes = [i["data"]["code"] for i in items if i["event"] == "progress"]
    assert codes.index("DATASET_VERIFIED") < codes.index("CHECKPOINT_VERIFIED") < codes.index("INFERENCE_COMPLETED")
    assert codes[-1] == "RUN_PERSISTED"
    seq = [int(i["id"]) for i in items if i["event"] == "progress"]
    assert seq == sorted(seq) and seq == list(range(1, len(seq) + 1))
    final = items[-1]
    assert final["event"] == "result"
    stored = json.loads((tmp_path / f"{final['data']['run_id']}.json").read_text())
    assert stored["record_sha256"] == final["data"]["record_sha256"] and stored["events"] and len(stored["events"]) == len(seq)
    assert client.get("/api/registry/integrity").json()["ok"]


def test_live_stream_reports_a_refused_run_as_an_error_event(client, tmp_path, monkeypatch):
    frozen = json.loads(main.CHECKPOINT_MANIFEST.read_text())
    for entry in frozen["checkpoints"]:
        if entry["path"] == "results/R2/M2/seed_11/model.pt":
            entry["sha256"] = "0" * 64
    altered = tmp_path / "altered_manifest.json"
    altered.write_text(json.dumps(frozen))
    monkeypatch.setattr(main, "CHECKPOINT_MANIFEST", altered)
    items = parse_sse(client.post("/api/runs/stream", json=REQUEST).text)
    assert items[-1]["event"] == "error" and items[-1]["data"]["status"] == 409 and "frozen manifest" in items[-1]["data"]["detail"]
    assert not [i for i in items if i["event"] == "result"]
    assert [p.name for p in tmp_path.glob("*.json")] == ["altered_manifest.json"]


def test_invalid_stream_request_is_rejected_before_streaming(client):
    assert client.post("/api/runs/stream", json={**REQUEST, "horizon": 9999}).status_code == 422
    assert client.post("/api/runs/stream", json={**REQUEST, "path": "/etc/passwd"}).status_code == 422
