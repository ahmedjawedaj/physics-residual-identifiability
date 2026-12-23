"""Gauge lane: the Phase 22 models (M2, M4, gauge-fixed M5) run live, verified, and never mixed with the original 60."""
import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.backend import gauge_models as gm
from app.backend import main, monitor
from e2lab.models import GraphDynamics
from e2lab.phase22_gauge import GaugeFixedDynamics, effective

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / "runs/phase22/APP_MODELS.json").read_text())["models"]
M5 = "R1-M5-d301000"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "RUNS", tmp_path / "runs")
    return TestClient(main.app)


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """A private copy of the manifest and one M5 model with its test data, so tests can damage files safely."""
    row = next(m for m in MODELS if m["id"] == M5)
    data = Path("runs/phase21/draws/301000/data/R1_test.npz")
    others = [data.with_name(f"R1_{s}.npz") for s in ("val", "ood_energy")]
    for rel in (Path("runs/phase22/APP_MODELS.json"), Path("runs/phase22/APP_MODELS.sha256"), Path(row["path"]), data, *others):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp_path / rel)
    monkeypatch.setattr(gm, "PROJECT", tmp_path)
    monkeypatch.setattr(gm, "MANIFEST", tmp_path / "runs/phase22/APP_MODELS.json")
    return {"root": tmp_path, "model": tmp_path / row["path"], "data": tmp_path / data, "row": row}


def post(client, model_id=M5, **kw):
    body = {"regime": model_id[:2], "model_id": model_id, "split": "test", "sample_index": 0, "horizon": 50, **kw}
    return client.post("/api/runs", json=body)


# ------------------------------------------------------------------ manifest
def test_manifest_rebuilds_byte_for_byte_from_the_saved_study():
    p = subprocess.run([sys.executable, str(ROOT / "app/scripts/build_gauge_manifest.py"), "--check"], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr


def test_selection_is_complete_so_no_model_was_picked_by_result():
    cells = {}
    for m in MODELS:
        cells.setdefault((m["setting"], m["regime"], m["variant"]), set()).add(m["draw"])
    want = {("base", r, v) for r in ("R0", "R1", "R2", "R3") for v in ("M2", "M4", "M5")} | {("tuned", r, v) for r in ("R0", "R1", "R2", "R3") for v in ("M2", "M5")}
    assert set(cells) == want and all(d == set(range(301000, 301010)) for d in cells.values())
    assert {m["iterations"] for m in MODELS} == {180} and {m["seed"] for m in MODELS} == {11}
    assert not {m["id"] for m in MODELS} & main.registry_ids()


def test_original_lane_is_unchanged(client):
    h = client.get("/api/health").json()
    assert (h["models_available"], h["frozen_checkpoints"], h["gauge_models_available"]) == (60, 60, 200)
    models = client.get("/api/models").json()["models"]
    assert len(models) == 60 and {m["variant"] for m in models} == {"M0", "M1", "M2", "M3", "M4"}
    s = client.get("/api/monitor/audit").json()["summary"]
    assert (s["models"], s["hybrids_with_k_and_residual"], s["reported_wrong"], s["flagged"]) == (60, 36, 16, 14)
    r = post(client, "R2-M2-s11").json()
    assert "family" not in r["metadata"] and r["verification"]["checkpoint_manifest_sha256"] == h["checkpoint_manifest_sha256"]


# ------------------------------------------------------------------ M5 is loaded as M5
def test_m5_weights_would_load_silently_as_m2_and_give_other_forces():
    """The trap this lane guards against: identical tensor names and shapes, different force law."""
    differs = 0
    for row in [m for m in MODELS if m["variant"] == "M5" and m["draw"] == 301000]:
        ck = torch.load(ROOT / row["path"], map_location="cpu", weights_only=True)
        wrong = GraphDynamics("M2", hidden=ck["hidden"])
        wrong.load_state_dict(ck["weights"])   # no error, which is the problem
        right, _ = gm.load(row["id"])
        assert isinstance(right, GaugeFixedDynamics)
        assert abs(effective(right)["residual_linear_slope"]) < 1e-3
        gap = abs(effective(wrong)["residual_linear_slope"])
        differs += gap > gm.SLOPE_TOLERANCE
        with pytest.raises(Exception) as e:
            gm.check_network(row, wrong)
        assert e.value.status_code == 409
    assert differs == 8


def test_the_plain_class_refuses_the_m5_name():
    with pytest.raises(ValueError):
        GraphDynamics("M5")


def test_known_and_learned_forces_follow_the_m5_formula(client):
    run = post(client, "R2-M5-d301000", split="ood_energy", horizon=20).json()
    net, row = gm.load("R2-M5-d301000")
    q, v = (torch.tensor(run["trajectory"]["prediction"][k], dtype=torch.float32) for k in ("position", "velocity"))
    e = torch.tensor(run["trajectory"]["edges"])
    d, w = q[:, e[:, 1]] - q[:, e[:, 0]], v[:, e[:, 1]] - v[:, e[:, 0]]
    with torch.no_grad():
        a, b = net.residual.net(torch.stack([d * d, w * w], -1)).unbind(-1)
        a0 = net.residual.net(torch.zeros(2))[0]
    assert np.allclose(run["trajectory"]["forces"]["known"], (row["fitted_k"] * d).numpy(), atol=1e-6)
    assert np.allclose(run["trajectory"]["forces"]["learned"], (d * (a - a0) + w * b).numpy(), atol=1e-6)


# ------------------------------------------------------------------ live runs
@pytest.mark.parametrize("model_id", ["R0-M5-d301003", "R1-M5-d301000", "R2-M5-d301009-k10", "R3-M5-d301005", "R1-M4-d301002", "R2-M2-d301001-k10"])
def test_live_rollouts_reproduce_the_stored_evaluation(model_id):
    """Average the app's own single-trajectory runs over all 40 test trajectories and compare with eval.json at step 50."""
    row = next(m for m in MODELS if m["id"] == model_id)
    stored = json.loads((ROOT / row["path"]).with_name("eval.json").read_text())["sets"]["test"]["pos_rmse"]["50"]
    sq = []
    for i in range(40):
        t = main.compute(main.RunRequest(regime=row["regime"], model_id=model_id, sample_index=i, horizon=50), "0" * 32)["trajectory"]
        sq.append(np.mean((np.array(t["prediction"]["position"][50]) - np.array(t["reference"]["position"][50])) ** 2))
    assert abs(np.sqrt(np.mean(sq)) - stored) < 1e-5 + 1e-3 * stored


def test_run_is_sealed_registered_verified_and_bundled(client):
    run = post(client).json()
    meta, row = run["metadata"], next(m for m in MODELS if m["id"] == M5)
    assert (meta["family"], meta["draw"], meta["setting"], meta["iterations"], meta["k_lr_mult"]) == ("phase22_gauge", 301000, "base", 180, 1.0)
    assert meta["checkpoint_sha256"] == row["sha256"] and abs(run["metrics"]["fitted_k"] - row["fitted_k"]) < 1e-6
    assert run["verification"]["checkpoint_manifest_sha256"] == client.get("/api/gauge/models").json()["manifest_sha256"]
    assert client.get(f"/api/runs/{run['run_id']}/verify").json()["status"] == "verified"
    assert client.get(f"/api/runs/{run['run_id']}/bundle").status_code == 200
    rows = client.get("/api/registry/runs", params={"model_id": M5}).json()["runs"]
    assert [r["run_id"] for r in rows] == [run["run_id"]] and rows[0]["status"] == "sealed_ok"
    with client.stream("POST", "/api/runs/stream", json=run["request"]) as r:
        text = "".join(r.iter_text())
    assert "CHECKPOINT_VERIFIED" in text and "event: result" in text


@pytest.mark.parametrize("split,nodes", [("test", 6), ("ood_energy", 6), ("ood_size", 8), ("ood_topology", 8)])
def test_every_split_runs_and_matches_its_reference(client, split, nodes):
    run = post(client, "R3-M5-d301004-k10", split=split, horizon=200, sample_index=39).json()
    assert run["metadata"]["nodes"] == nodes and run["verification"]["reference_parity_max_abs"] < 1e-6


# ------------------------------------------------------------------ refusals
@pytest.mark.parametrize("model_id,code", [
    ("R1-M5-s11", 422), ("R1-M3-d301000", 422), ("R1-M4-d301000-k10", 422), ("R1-M5-d301000-k3", 422), ("../R1-M5-d301000", 422),
    ("R1-M5-d301000\n", 422), ("R1-M5-d301077", 404)])
def test_unknown_ids_are_refused(client, model_id, code):
    r = client.post("/api/runs", json={"regime": "R1", "model_id": model_id})
    assert r.status_code == code


def test_regime_mismatch_is_refused(client):
    assert post(client, M5, regime="R2").status_code == 422


def test_a_modified_model_file_is_refused(client, sandbox):
    assert post(client).status_code == 200
    raw = bytearray(sandbox["model"].read_bytes()); raw[-40] ^= 1; sandbox["model"].write_bytes(bytes(raw))
    r = post(client)
    assert r.status_code == 409 and "manifest" in r.json()["detail"]


def rehash():
    gm.MANIFEST.with_suffix(".sha256").write_text(hashlib.sha256(gm.MANIFEST.read_bytes()).hexdigest() + "  x\n")


STREAM = {"model_id": M5, "shift_split": "ood_energy", "n": 5}


def test_stream_refuses_a_modified_model_even_after_it_was_loaded(client, sandbox):
    assert client.get("/api/monitor/stream", params=STREAM).status_code == 200
    raw = bytearray(sandbox["model"].read_bytes()); raw[-40] ^= 1; sandbox["model"].write_bytes(bytes(raw))
    assert client.get("/api/monitor/stream", params=STREAM).status_code == 409


def test_stream_checks_both_the_data_file_and_the_state_array(client, sandbox):
    good = sandbox["data"].read_bytes()
    with np.load(io.BytesIO(good)) as z:
        parts = {k: z[k].copy() for k in z.files}
    parts["states"][0, 0, 0, 0] += 1e-3
    np.savez(sandbox["data"], **parts)
    r = client.get("/api/monitor/stream", params=STREAM)
    assert r.status_code == 409 and "file hash" in r.json()["detail"]
    m = json.loads(gm.MANIFEST.read_text())                    # now the file hash agrees but the state hash does not
    m["datasets"]["301000"]["files"]["R1_test"]["file_sha256"] = hashlib.sha256(sandbox["data"].read_bytes()).hexdigest()
    gm.MANIFEST.write_text(json.dumps(m)); rehash()
    r = client.get("/api/monitor/stream", params=STREAM)
    assert r.status_code == 409 and "state hash" in r.json()["detail"]


def test_stream_numbers_come_from_the_draw_and_not_from_the_original_split(client):
    net, row = gm.load(M5)
    x, e, dt = monitor.load_gauge_split(row, "test")
    want = monitor._traj_stats(net, x, e, dt, range(5))["one_step"]
    pts = client.get("/api/monitor/stream", params=STREAM).json()["points"][:5]
    assert np.allclose([p["one_step_rmse"] for p in pts], want, rtol=1e-6)
    ox, oe, odt = monitor.load_split("R1", "test")
    assert not np.allclose(want, monitor._traj_stats(net, ox, oe, odt, range(5))["one_step"], rtol=1e-3)


@pytest.mark.parametrize("lane", ["gauge", "original"])
def test_a_cached_audit_still_notices_a_changed_checkpoint(client, monkeypatch, lane):
    url = "/api/gauge/audit" if lane == "gauge" else "/api/monitor/audit"
    assert client.get(url).status_code == 200 and client.get(url).status_code == 200
    target = ROOT / next(m for m in MODELS if m["id"] == M5)["path"] if lane == "gauge" else ROOT / "results/R1/M2/seed_11/model.pt"
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: real(self)[:-1] + b"!" if self == target else real(self))
    assert client.get(url).status_code == 409


def test_an_edited_manifest_is_noticed_after_a_good_one_was_read(client, sandbox):
    assert client.get("/api/gauge/models").json()["models"][0]["setting"] == "base"
    m = json.loads(gm.MANIFEST.read_text()); m["models"] = m["models"][:3]
    gm.MANIFEST.write_text(json.dumps(m)); rehash()
    assert len(client.get("/api/gauge/models").json()["models"]) == 3


@pytest.mark.parametrize("text", ["[]", "null", "{", '{"models": 3}', '{"models": []}', '{"models": [{"id": "R1-M5-d301000"}]}'])
def test_a_badly_shaped_manifest_is_refused_without_a_server_error(client, sandbox, text):
    gm.MANIFEST.write_text(text); rehash()
    assert client.get("/api/gauge/models").status_code == 409 and post(client).status_code == 409
    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["status"] == "ok" and h.json()["gauge_models_available"] == 0


def test_health_counts_model_files_and_not_only_the_list(client, sandbox):
    assert client.get("/api/health").json()["gauge_models_available"] == 1


def test_modified_data_is_refused_before_it_is_parsed(client, sandbox):
    sandbox["data"].write_bytes(sandbox["data"].read_bytes()[:-500])
    assert post(client).status_code == 409


def test_an_edited_or_missing_manifest_closes_the_gauge_lane_only(client, sandbox):
    m = gm.MANIFEST
    m.write_text(m.read_text().replace('"base"', '"best"', 1))
    assert post(client).status_code == 409 and client.get("/api/gauge/models").status_code == 409
    m.unlink()
    assert post(client).status_code == 503 and client.get("/api/gauge/audit").status_code == 503
    h = client.get("/api/health").json()
    assert (h["status"], h["models_available"], h["gauge_models_available"]) == ("ok", 60, 0)
    assert post(client, "R1-M2-s11").status_code == 200


def test_a_relabelled_checkpoint_is_refused(sandbox):
    """Same weights saved under the M2 name and re-hashed: the class check still refuses it."""
    ck = torch.load(sandbox["model"], map_location="cpu", weights_only=True)
    buf = io.BytesIO(); torch.save({**ck, "variant": "M2"}, buf)
    with pytest.raises(Exception) as e:
        gm.load_network(sandbox["row"], buf.getvalue())
    assert e.value.status_code == 409


# ------------------------------------------------------------------ monitor
def test_gauge_audit_numbers_and_the_m5_blind_spot(client):
    a = client.get("/api/gauge/audit").json()
    assert a["summary"]["models"] == 200 == len(a["rows"]) and len(a["groups"]) == 20
    g = {(x["setting"], x["regime"], x["variant"]): x for x in a["groups"]}
    assert all(x["models"] == 10 for x in a["groups"])
    m5 = [r for r in a["rows"] if r["variant"] == "M5"]
    assert not any(r["flagged"] for r in m5) and max(abs(r["residual_slope"]) for r in m5) < 1e-3
    assert all(r["reported_wrong"] == r["effective_wrong"] for r in m5), "in M5 a wrong k cannot be repaired by adding the slope"
    assert "never flag" in a["blind_spot"]
    assert abs(a["fresh_seed_error_ratio"]["R1"] - 1.06) < 0.01 and abs(a["fresh_seed_error_ratio"]["R2"] - 0.66) < 0.01
    # M2 hides stiffness in the residual at the base setting, M5 does not, and M5 pays with a larger forecast error there.
    for r in ("R1", "R2"):
        assert g[("base", r, "M2")]["flagged"] == 10 and g[("base", r, "M2")]["effective_wrong"] == 0
        assert abs(g[("base", r, "M5")]["mean_reported_k"] - 1) < 0.06
        assert g[("base", r, "M5")]["geomean_test_position_rmse_50"] > 3 * g[("base", r, "M2")]["geomean_test_position_rmse_50"]
    assert g[("base", "R3", "M5")]["reported_wrong"] > 0 and abs(g[("tuned", "R3", "M5")]["mean_reported_k"] - 1.3) < 0.02


def test_the_report_ratios_come_from_two_seeds_and_the_app_ratios_from_one():
    """The page says the report averages two optimiser seeds and gives 3.5 (R1) and 4.0 (R2)."""
    logs = {}
    for f in (ROOT / "runs/phase22/models").glob("*/*/eval.json"):
        e = json.loads(f.read_text()); s, hp = e["spec"], e["spec"]["hp"]
        if (s["method"] in ("M2", "M5") and s["regime"] in ("R1", "R2") and s["k_init"] == 0.7 and s["n_train"] == 200 and hp["iterations"] == 180
                and "k_lr_mult" not in hp and "noise" not in s and hp["lr"] == 0.012 and s["seed"] in (11, 22)):
            logs.setdefault((s["regime"], s["method"], s["seed"]), []).append(np.log(e["sets"]["test"]["pos_rmse"]["50"]))
    ratio = lambda r, seeds: float(np.exp(np.mean([np.mean(logs[r, "M5", s]) - np.mean(logs[r, "M2", s]) for s in seeds])))  # noqa: E731
    assert (round(ratio("R1", (11, 22)), 1), round(ratio("R2", (11, 22)), 1)) == (3.5, 4.0)
    assert (round(ratio("R1", (11,)), 1), round(ratio("R2", (11,)), 1)) == (3.8, 3.9)


def test_wrong_m5_models_still_carry_stiffness_away_from_rest():
    """The blind-spot text says the residual can make up part of the missing stiffness. In R3 at the base setting it does."""
    carried = []
    for row in [m for m in MODELS if (m["regime"], m["variant"], m["setting"]) == ("R3", "M5", "base")]:
        net, _ = gm.load(row["id"])
        x, e, _ = monitor.load_gauge_split(row, "test")
        with torch.no_grad():
            d, _, g = net.forces(x.flatten(0, 1), e)
        carried.append(float((d * g).sum() / (d * d).sum()))
    assert 0.15 < np.mean(carried) < 0.21


def test_stream_monitor_accepts_gauge_models_with_their_own_data(client):
    j = client.get("/api/monitor/stream", params={"model_id": "R2-M5-d301000", "shift_split": "ood_energy", "n": 10}).json()
    assert len(j["points"]) == 20 and j["baseline"]["trajectories"] == 40
    x, e, dt = monitor.load_gauge_split(gm.entry("R2-M5-d301000")[0], "test")
    assert np.array_equal(x.numpy(), np.load(ROOT / "runs/phase21/draws/301000/data/R2_test.npz")["states"])
    assert client.get("/api/monitor/stream", params={"model_id": "R2-M5-s11"}).status_code == 422
    assert client.get("/api/monitor/stream", params={"model_id": "R2-M5-d301077"}).status_code == 404
