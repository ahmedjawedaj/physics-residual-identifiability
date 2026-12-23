"""Read-only model registry and reproducible graph inference runs."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

from e2lab.models import GraphDynamics, VALID_MODELS, rollout
from e2lab.physics import REGIMES, energy, graph, simulate
from . import gauge_models, registry, streaming
from .monitor import router as monitor_router, TelemetryMiddleware
from .research import router as research_router

PROJECT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("PHYSCOPE_RUNS_DIR", str(PROJECT / "app" / "backend" / "runs")))
SEEDS = (11, 22, 33)
SPLITS = ("test", "ood_energy", "ood_size", "ood_topology")
# Frozen evidence the API verifies against. Tests may monkeypatch these paths.
CHECKPOINT_MANIFEST = PROJECT / "results" / "run_manifest.json"
DATASET_MANIFEST = PROJECT / "data" / "manifest.json"
SERVICE_VERSION = "0.5.0"
REPRODUCTION_TOLERANCE = 1e-6

app = FastAPI(title="PhyScope API", version=SERVICE_VERSION)
app.include_router(research_router)
app.include_router(monitor_router)
app.include_router(gauge_models.router)
app.add_middleware(TelemetryMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000",
                                              "http://localhost:3001", "http://127.0.0.1:3001"],
                   allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def seal(record: dict) -> str:
    """SHA-256 of the record without its own seal. Detects accidental or deliberate edits."""
    return sha_bytes(canonical({k: v for k, v in record.items() if k != "record_sha256"}))


def frozen_checkpoint_hashes() -> tuple[dict[str, str], str]:
    """Expected checkpoint hashes from the frozen manifest, keyed by project-relative path."""
    if not CHECKPOINT_MANIFEST.is_file():
        raise HTTPException(503, "frozen checkpoint manifest unavailable")
    data = json.loads(CHECKPOINT_MANIFEST.read_text())
    return ({Path(c["path"]).as_posix(): c["sha256"] for c in data["checkpoints"]},
            digest(CHECKPOINT_MANIFEST))


def frozen_state_hash(regime: str, split: str) -> str:
    return json.loads(DATASET_MANIFEST.read_text())["regimes"][regime][split]["state_sha256"]


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    regime: str = "R2"
    model_id: str | None = None
    seed: int = 11
    variant: str = "M2"
    split: str = "test"
    sample_index: int = Field(default=0, ge=0, le=199)
    horizon: int = Field(default=50, ge=1, le=200)
    horizon_steps: int | None = Field(default=None, ge=1, le=200)

    @model_validator(mode="after")
    def validate_choices(self):
        if self.regime not in REGIMES or self.split not in SPLITS:
            raise ValueError("unknown regime or split")
        if self.seed not in SEEDS or self.variant not in VALID_MODELS:
            raise ValueError("unsupported model or seed")
        # Gauge ids are only checked for shape here. compute() looks them up, so a missing or edited gauge manifest
        # answers with its own error instead of looking like a bad request.
        if self.model_id is not None and not gauge_models.is_gauge_id(self.model_id) and self.model_id not in registry_ids():
            raise ValueError("model is not in approved registry")
        return self


def registry_ids():
    return {f"{r}-{v}-s{s}" for r in REGIMES for v in VALID_MODELS for s in SEEDS
            if (PROJECT / "results" / r / v / f"seed_{s}" / "model.pt").is_file()}


def model_info(regime: str, variant: str, seed: int):
    path = PROJECT / "results" / regime / variant / f"seed_{seed}" / "model.pt"
    summary = path.with_name("train_summary.json")
    if not path.is_file() or not summary.is_file():
        raise HTTPException(404, "approved checkpoint unavailable")
    meta = json.loads(summary.read_text())
    if (meta.get("regime"), meta.get("variant"), meta.get("seed")) != (regime, variant, seed):
        raise HTTPException(409, "checkpoint training metadata mismatch")
    frozen, _ = frozen_checkpoint_hashes()
    actual = digest(path)
    expected = frozen.get(path.relative_to(PROJECT).as_posix())
    return {"id": f"{regime}-{variant}-s{seed}", "regime": regime, "variant": variant,
            "seed": seed, "checkpoint_sha256": actual,
            "matches_frozen_manifest": expected is not None and expected == actual,
            "fitted_k": meta.get("fitted_k"), "best_val_mse": meta.get("best_val_mse"),
            "checkpoint_path": path, "summary_path": summary}


@app.get("/api/health")
def health():
    problems = []
    try:
        frozen, manifest_sha = frozen_checkpoint_hashes()
    except HTTPException as exc:
        frozen, manifest_sha = {}, None
        problems.append(str(exc.detail))
    if not DATASET_MANIFEST.is_file():
        problems.append("dataset manifest unavailable")
    try:
        RUNS.mkdir(parents=True, exist_ok=True)
        probe = RUNS / f".probe-{uuid.uuid4().hex}"
        probe.write_text("ok"); probe.unlink()
        writable = True
    except OSError:
        writable = False
        problems.append("runs directory is not writable")
    return {"status": "ok" if not problems else "degraded", "problems": problems,
            "service_version": SERVICE_VERSION, "models_available": len(registry_ids()),
            "gauge_models_available": gauge_models.available(),
            "frozen_checkpoints": len(frozen), "checkpoint_manifest_sha256": manifest_sha,
            "runs_dir_writable": writable, "torch_version": torch.__version__}


@app.get("/api/regimes")
def regimes():
    return {"regimes": [{"id": key, "label": key, "physics": val} for key, val in REGIMES.items()]}


@app.get("/api/models")
def models():
    return {"models": [{k: v for k, v in model_info(r, m, s).items() if not k.endswith("_path")}
                       for r in REGIMES for m in VALID_MODELS for s in SEEDS
                       if f"{r}-{m}-s{s}" in registry_ids()]}


def event(events: list[dict], stage: str, code: str, message: str, level: str = "info"):
    events.append({"sequence": len(events) + 1, "timestamp": datetime.now(timezone.utc).isoformat(),
                   "level": level, "stage": stage, "code": code, "message": message})


def compute(req: RunRequest, run_id: str, sink: list | None = None):
    """Run one approved checkpoint against one saved trajectory. Pure: persists nothing.

    Bytes that are hashed are the same bytes that are loaded, and the hash is compared with the
    frozen manifest, not with a value derived from the same file.
    """
    model_id = req.model_id or f"{req.regime}-{req.variant}-s{req.seed}"
    gauge, gauge_manifest_sha, gauge_data = None, None, None
    if gauge_models.is_gauge_id(model_id):
        gauge, gauge_manifest_sha = gauge_models.entry(model_id)
        r, variant = gauge["regime"], gauge["variant"]
    else:
        if model_id not in registry_ids():
            raise HTTPException(404, "approved checkpoint unavailable")
        r, variant, seed_text = model_id.split("-")
    if r != req.regime:
        raise HTTPException(422, "model and regime mismatch")
    model = gauge if gauge else model_info(r, variant, int(seed_text[1:]))
    horizon = req.horizon_steps if req.horizon_steps is not None else req.horizon
    if gauge:
        gauge_data = gauge_models.dataset(gauge, req.split)
        source = gauge_data["path"]
    else:
        source = PROJECT / "data" / f"{r}_{req.split}.npz"
    if not source.is_file():
        raise HTTPException(404, "dataset split unavailable")
    events: list[dict] = sink if sink is not None else []
    started = time.perf_counter()
    event(events, "validating_input", "INPUT_ACCEPTED", "Approved experiment configuration validated")
    if gauge and digest(source) != gauge_data["file_sha256"]:
        raise HTTPException(409, "dataset file hash mismatch")
    with np.load(source, allow_pickle=False) as z:
        states, edges, dt = z["states"], z["edges"].copy(), float(z["dt"])
        if req.sample_index >= len(states) or horizon >= states.shape[1]:
            raise HTTPException(422, "sample or horizon outside saved split")
        initial = states[req.sample_index, 0].copy()
        saved = states[req.sample_index, :horizon + 1].copy()
    expected_state_sha = gauge_data["state_sha256"] if gauge else frozen_state_hash(r, req.split)
    if sha_bytes(states.tobytes()) != expected_state_sha:
        raise HTTPException(409, "dataset state hash mismatch")
    dataset_sha = digest(source)
    event(events, "verifying_dataset", "DATASET_VERIFIED",
          f"Saved split state array matches frozen data manifest ({expected_state_sha[:16]}…)")
    event(events, "resolving_model", "MODEL_RESOLVED", f"Selected {model_id}")
    if gauge:
        manifest_sha = gauge_manifest_sha
        checkpoint_bytes = gauge_models.checkpoint_bytes(gauge)   # refuses bytes that differ from the gauge manifest
        checkpoint_sha = expected_ckhash = gauge["sha256"]
        network = gauge_models.load_network(gauge, checkpoint_bytes)
    else:
        ckpath = model["checkpoint_path"]
        checkpoint_bytes = ckpath.read_bytes()
        checkpoint_sha = sha_bytes(checkpoint_bytes)
        frozen, manifest_sha = frozen_checkpoint_hashes()
        expected_ckhash = frozen.get(ckpath.relative_to(PROJECT).as_posix())
        if expected_ckhash is None:
            raise HTTPException(409, "checkpoint is not listed in the frozen manifest")
        if checkpoint_sha != expected_ckhash:
            raise HTTPException(409, "checkpoint does not match the frozen manifest")
        ck = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
        if ck["variant"] != variant:
            raise HTTPException(409, "checkpoint variant mismatch")
        network = GraphDynamics(variant, hidden=ck["hidden"]).eval()
        network.load_state_dict(ck["weights"])
    event(events, "verifying_checkpoint", "CHECKPOINT_VERIFIED",
          f"SHA-256 {checkpoint_sha[:16]}… equals the {'gauge' if gauge else 'frozen'} manifest entry; the verified bytes were loaded")

    # Recompute a numerical reference; verify the saved test source for parity.
    times, reference = simulate(initial.reshape(-1), edges, regime=r, steps=horizon + 1,
                                end=horizon * dt)
    parity = float(np.max(np.abs(reference - saved)))
    if parity > 2e-5:
        raise HTTPException(409, f"saved reference parity failed ({parity:.3g})")
    event(events, "running_reference", "REFERENCE_COMPUTED", "DOP853 reference reproduced from initial state")
    torch.set_num_threads(1)
    with torch.no_grad():
        predicted = rollout(network, torch.from_numpy(initial).unsqueeze(0),
                            torch.from_numpy(edges), dt, horizon)[0].numpy()
        sf = torch.from_numpy(predicted.astype(np.float32))
        known, learned = [], []
        for frame in sf:
            _, prior, residual = network.forces(frame.unsqueeze(0), torch.from_numpy(edges))
            known.append(prior[0].numpy().tolist())
            learned.append(residual[0].numpy().tolist())
    event(events, "running_inference", "INFERENCE_COMPLETED", "PyTorch checkpoint produced trajectory and forces")
    delta = predicted - reference
    params = REGIMES[r]
    reference_energy = energy(reference, edges, k=params["k"], beta=params["beta"], delta_k=params["delta_k"])
    predicted_energy = energy(predicted, edges, k=params["k"], beta=params["beta"], delta_k=params["delta_k"])
    metrics = {"position_rmse": float(np.sqrt(np.mean(delta[:, 0] ** 2))),
               "velocity_rmse": float(np.sqrt(np.mean(delta[:, 1] ** 2))),
               "joint_rmse": float(np.sqrt(np.mean(delta ** 2))),
               "final_position_rmse": float(np.sqrt(np.mean(delta[-1, 0] ** 2))),
               "energy_drift_reference": float(reference_energy[-1] - reference_energy[0]),
               "energy_drift_predicted": float(predicted_energy[-1] - predicted_energy[0]),
               "fitted_k": float(network.k.detach()) if network.k is not None else None,
               "reference_parity_max_abs": parity}
    trajectory = {"time": times.tolist(), "reference": {"position": reference[:, 0].tolist(),
                     "velocity": reference[:, 1].tolist()},
                  "prediction": {"position": predicted[:, 0].tolist(), "velocity": predicted[:, 1].tolist()},
                  "forces": {"known": known, "learned": learned}, "edges": edges.tolist()}
    event(events, "computing_metrics", "METRICS_COMPUTED", "Trajectory, state and energy metrics computed")
    metadata = {"checkpoint_sha256": checkpoint_sha, "dataset_sha256": dataset_sha,
                "regime": r, "variant": variant, "seed": model["seed"], "split": req.split,
                "sample_index": req.sample_index, "horizon": horizon, "dt": dt, "nodes": initial.shape[-1],
                "topology": "ring" if req.split == "ood_topology" else "chain",
                "reference_solver": "scipy_DOP853", "model_integrator": "torch_RK4",
                "runtime_ms": round((time.perf_counter() - started) * 1000, 3),
                **(gauge_models.run_metadata(gauge) if gauge else {})}
    request = {"regime": r, "model_id": model_id, "split": req.split,
               "sample_index": req.sample_index, "horizon": horizon}
    body = json.dumps(request, separators=(",", ":"))
    return {"run_id": run_id, "status": "completed", "mode": "live",
            "execution": "synchronous_completed_run", "regime": r, "model_id": model_id,
            "request": request, "metrics": metrics, "trajectory": trajectory, "events": events,
            "metadata": metadata,
            "provenance": {
                "prediction": {"kind": "trained_model_inference", "model_id": model_id,
                               "checkpoint_sha256": checkpoint_sha, "integrator": "torch_RK4",
                               "torch": torch.__version__},
                "reference": {"kind": "numerical_simulation", "solver": "scipy_DOP853",
                              "note": "Recomputed from the saved initial state; agrees with the saved "
                                      f"dataset trajectory to {parity:.3g} (max abs)."},
                "forces": {"layout": "per edge, evaluated on the predicted states",
                           "known": "analytic known-physics term of the model (k * extension)",
                           "learned": "neural residual term of the model" if variant != "M5" else
                                      "neural residual term with its displacement slope at rest removed (gauge-fixed)"}},
            "verification": {
                "checkpoint_matches_frozen_manifest": True, "expected_checkpoint_sha256": expected_ckhash,
                "checkpoint_manifest_sha256": manifest_sha,
                "dataset_state_matches_frozen_manifest": True, "expected_state_sha256": expected_state_sha,
                "reference_parity_max_abs": parity},
            "reproduce": {"method": "POST", "path": "/api/runs", "body": request,
                          "curl": f"curl -s -X POST http://127.0.0.1:8012/api/runs "
                                  f"-H 'Content-Type: application/json' -d '{body}'"}}


def execute(req: RunRequest, sink: list | None = None):
    result = compute(req, uuid.uuid4().hex, sink)
    event(result["events"], "packaging_evidence", "RUN_PERSISTED",
          "Run record sealed (SHA-256) and saved with source digests")
    result["record_sha256"] = seal(result)
    RUNS.mkdir(parents=True, exist_ok=True)
    target = RUNS / f"{result['run_id']}.json"
    tmp = RUNS / f"{result['run_id']}.pending"
    tmp.write_text(json.dumps(result, allow_nan=False))
    os.replace(tmp, target)
    try:
        c = registry.connect(RUNS)
        try:
            registry.index_file(c, target, seal)
        finally:
            c.close()
    except Exception:  # noqa: BLE001 - the sealed file is the evidence, a failed index never blocks it
        pass
    return result


@app.post("/api/runs")
def create_run(request: RunRequest):
    return execute(request)


def stored(run_id: str):
    try:
        uuid.UUID(hex=run_id)
    except ValueError:
        raise HTTPException(404, "run not found") from None
    path = RUNS / f"{run_id}.json"
    if not path.is_file():
        raise HTTPException(404, "run not found")
    record = json.loads(path.read_text())
    if "record_sha256" in record and seal(record) != record["record_sha256"]:
        raise HTTPException(409, "run record failed its integrity check and was rejected")
    return record


@app.get("/api/runs")
def list_runs():
    rows = []
    for p in sorted(RUNS.glob("*.json"), reverse=True)[:100]:
        x = json.loads(p.read_text())
        rows.append({"run_id": x["run_id"], "status": x["status"], "model_id": x["model_id"],
                     "regime": x["regime"], "metrics": x["metrics"], "metadata": x["metadata"],
                     "sealed": "record_sha256" in x})
    return {"runs": rows}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return stored(run_id)


@app.get("/api/runs/{run_id}/trajectory")
def get_trajectory(run_id: str):
    return stored(run_id)["trajectory"]


@app.get("/api/runs/{run_id}/metrics")
def get_metrics(run_id: str):
    return stored(run_id)["metrics"]


@app.get("/api/runs/{run_id}/events")
def get_events(run_id: str):
    return {"events": stored(run_id)["events"]}


@app.get("/api/runs/{run_id}/artifacts")
def get_artifacts(run_id: str):
    record = stored(run_id)
    return {"run_id": run_id, "artifacts": [{"type": "run_record", "uri": f"/api/runs/{run_id}",
             "sha256": digest(RUNS / f"{run_id}.json")},
            {"type": "checkpoint", "sha256": record["metadata"]["checkpoint_sha256"]},
            {"type": "dataset", "sha256": record["metadata"]["dataset_sha256"]}],
            "bundle_uri": f"/api/runs/{run_id}/bundle", "verify_uri": f"/api/runs/{run_id}/verify"}


def _check(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}


def verify_record(record: dict) -> dict:
    """Independently re-check a stored run: seal, frozen hashes, and a full recomputation."""
    checks = []
    sealed = "record_sha256" in record
    checks.append(_check("record_seal", (not sealed) or seal(record) == record["record_sha256"],
                         "record matches its SHA-256 seal" if sealed else
                         "legacy record has no seal; only recomputation below can vouch for it"))
    meta = record["metadata"]
    req = RunRequest(regime=record["regime"], model_id=record["model_id"], split=meta["split"],
                     sample_index=meta["sample_index"], horizon=meta["horizon"])
    try:
        fresh = compute(req, record["run_id"])
    except HTTPException as exc:
        checks.append(_check("recomputation", False, f"recomputation refused: {exc.detail}"))
        return {"run_id": record["run_id"], "status": "failed", "sealed": sealed, "checks": checks}
    checks.append(_check("checkpoint_matches_frozen_manifest",
                         fresh["metadata"]["checkpoint_sha256"] == meta["checkpoint_sha256"],
                         "checkpoint bytes on disk equal the manifest entry and the hash recorded in the run"))
    checks.append(_check("dataset_matches_record", fresh["metadata"]["dataset_sha256"] == meta["dataset_sha256"],
                         "split file hash equals the hash recorded in the run"))
    diffs = {}
    for key in ("reference", "prediction"):
        for field in ("position", "velocity"):
            a = np.asarray(record["trajectory"][key][field], dtype=float)
            b = np.asarray(fresh["trajectory"][key][field], dtype=float)
            diffs[f"{key}_{field}"] = float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")
    worst = max(diffs.values())
    checks.append(_check("trajectory_reproduced", worst <= REPRODUCTION_TOLERANCE,
                         f"max abs difference {worst:.3g} against a fresh run (tolerance {REPRODUCTION_TOLERANCE:g})"))
    metric_gap = max(abs(record["metrics"][k] - fresh["metrics"][k])
                     for k in ("position_rmse", "velocity_rmse", "joint_rmse"))
    checks.append(_check("metrics_reproduced", metric_gap <= REPRODUCTION_TOLERANCE,
                         f"max metric difference {metric_gap:.3g}"))
    return {"run_id": record["run_id"], "status": "verified" if all(c["ok"] for c in checks) else "failed",
            "sealed": sealed, "max_abs_trajectory_difference": worst, "checks": checks,
            "note": "Verification shows this record is internally consistent and reproducible on this "
                    "machine. It does not show the model is scientifically correct."}


@app.get("/api/runs/{run_id}/verify")
def verify_run(run_id: str):
    return verify_record(stored(run_id))


@app.get("/api/runs/{run_id}/bundle")
def download_bundle(run_id: str):
    """Evidence bundle: exact run record, a fresh verification report, hashes and the reproduction request."""
    record = stored(run_id)
    raw = (RUNS / f"{run_id}.json").read_bytes()
    report = json.dumps(verify_record(record), indent=2).encode()
    reproduce = (f"Reproduce run {run_id}\n\n"
                 f"{record.get('reproduce', {}).get('curl', 'POST /api/runs with the request below')}\n\n"
                 f"request: {json.dumps(record.get('request', record['metadata']))}\n").encode()
    sums = "".join(f"{sha_bytes(data)}  {name}\n" for name, data in
                   (("run.json", raw), ("verification.json", report), ("REPRODUCE.txt", reproduce)))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("run.json", raw)
        z.writestr("verification.json", report)
        z.writestr("REPRODUCE.txt", reproduce)
        z.writestr("SHA256SUMS", sums)
    return Response(buffer.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="physcope-run-{run_id}.zip"'})


streaming.attach(app, sys.modules[__name__])
