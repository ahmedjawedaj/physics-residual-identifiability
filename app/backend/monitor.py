"""Monitor: label-free model audit, a drift monitor on streamed trajectories, and API telemetry.

Everything here reads approved, hash-checked checkpoints and frozen saved splits. The stream accepts models of the
original lane and of the Phase 22 gauge lane (gauge_models.py), each with its own data and manifest. The audit
uses model weights only (no labels). Labels (the tangent stiffness of each regime) are used afterwards
to score the audit. The stream monitor sets its alarm limit on the validation split, then reads a
healthy block (test) followed by a shifted block, and reports false alarms and detections.
"""
from __future__ import annotations

import io
import math
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Query

from e2lab.models import GraphDynamics, VALID_MODELS, rk4, rollout
from e2lab.phase22_gauge import effective
from e2lab.physics import REGIMES
from . import gauge_models

router = APIRouter(prefix="/api/monitor", tags=["monitor"])

FLAG_THRESHOLD = 0.10      # same limit as protocol TA_LABELFREE_V1: |residual slope at the origin|
WRONG_THRESHOLD = 0.10     # a reported stiffness is "wrong" if it is further than this from the truth
ALARM_Z = 3.0              # alarm when log10 one-step error is this many baseline sigmas above its mean
SHIFT_SPLITS = ("ood_energy", "ood_size", "ood_topology")
FORECAST_STEPS = 50
STREAM_ID = r"^R[0-3]-(M[0-4]-s(11|22|33)|M[245]-d3010\d\d|M[25]-d3010\d\d-k10)$"   # original lane or gauge lane
TANGENT = {r: p["k"] + p["delta_k"] for r, p in REGIMES.items()}
_STARTED = time.time()
_LOCK = threading.Lock()
_AUDIT_CACHE: dict = {}
_MODEL_CACHE: dict = {}


def _main():
    from . import main  # late import: main includes this router
    return main


# ----------------------------------------------------------------------------- models
def load_verified(model_id: str):
    """Load a checkpoint after comparing the loaded bytes with the frozen manifest."""
    main = _main()
    if model_id not in main.registry_ids():
        raise HTTPException(404, "approved checkpoint unavailable")
    regime, variant, seed_text = model_id.split("-")
    info = main.model_info(regime, variant, int(seed_text[1:]))
    frozen, _ = main.frozen_checkpoint_hashes()
    data = info["checkpoint_path"].read_bytes()
    sha = main.sha_bytes(data)
    if frozen.get(info["checkpoint_path"].relative_to(main.PROJECT).as_posix()) != sha:
        raise HTTPException(409, "checkpoint does not match the frozen manifest")
    key = (model_id, sha)
    with _LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key], info
    ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    net = GraphDynamics(variant, hidden=ck["hidden"]).eval()
    net.load_state_dict(ck["weights"])
    with _LOCK:
        _MODEL_CACHE[key] = net
    return net, info


def load_gauge_split(row: dict, split: str):
    """Saved split of the data draw a gauge model was evaluated on, checked against the gauge manifest."""
    main, src = _main(), gauge_models.dataset(row, split)
    if not src["path"].is_file():
        raise HTTPException(404, "dataset split unavailable")
    raw = src["path"].read_bytes()
    if main.sha_bytes(raw) != src["file_sha256"]:
        raise HTTPException(409, "dataset file hash mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        states, edges, dt = z["states"].copy(), z["edges"].copy(), float(z["dt"])
    if main.sha_bytes(states.tobytes()) != src["state_sha256"]:
        raise HTTPException(409, "dataset state hash mismatch")
    return torch.from_numpy(states).float(), torch.from_numpy(edges), dt


def load_split(regime: str, split: str):
    main = _main()
    path = main.PROJECT / "data" / f"{regime}_{split}.npz"
    if not path.is_file():
        raise HTTPException(404, "dataset split unavailable")
    with np.load(path, allow_pickle=False) as z:
        states, edges, dt = z["states"].copy(), z["edges"].copy(), float(z["dt"])
    if main.sha_bytes(states.tobytes()) != main.frozen_state_hash(regime, split):
        raise HTTPException(409, "dataset state hash mismatch")
    return torch.from_numpy(states).float(), torch.from_numpy(edges), dt


# ----------------------------------------------------------------------------- audit
def score(net, regime: str, variant: str) -> dict:
    """Read one model's stiffness from its weights, flag it without labels, then score the flag with the true value."""
    eff = effective(net)
    reported = float(net.k.detach()) if net.k is not None else None
    slope = eff["residual_linear_slope"] if variant != "M0" else 0.0
    truth = TANGENT[regime]
    rec = {"reported_k": reported, "residual_slope": slope, "k_eff": eff["k_eff"], "tangent_stiffness": truth,
           "reported_error": None if reported is None else abs(reported - truth),
           "effective_error": abs(eff["k_eff"] - truth),
           "hidden_stiffness_index": slope / eff["k_eff"] if eff["k_eff"] else None,
           "flagged": abs(slope) > FLAG_THRESHOLD}
    rec["reported_wrong"] = None if rec["reported_error"] is None else rec["reported_error"] > WRONG_THRESHOLD
    rec["effective_wrong"] = rec["effective_error"] > WRONG_THRESHOLD
    return rec


def audit_record(model_id: str) -> dict:
    net, info = load_verified(model_id)
    return {"id": model_id, "regime": info["regime"], "variant": info["variant"], "seed": info["seed"],
            **score(net, info["regime"], info["variant"]), "matches_frozen_manifest": bool(info["matches_frozen_manifest"])}


def audit_summary(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["reported_k"] is not None and r["variant"] != "M0"]   # hybrids with both parts
    tp = sum(1 for r in scored if r["flagged"] and r["reported_wrong"])
    fp = sum(1 for r in scored if r["flagged"] and not r["reported_wrong"])
    fn = sum(1 for r in scored if not r["flagged"] and r["reported_wrong"])
    tn = sum(1 for r in scored if not r["flagged"] and not r["reported_wrong"])
    return {"models": len(rows), "hybrids_with_k_and_residual": len(scored),
            "flagged": sum(1 for r in scored if r["flagged"]),
            "reported_wrong": sum(1 for r in scored if r["reported_wrong"]),
            "effective_wrong": sum(1 for r in scored if r["effective_wrong"]),
            "true_flags": tp, "false_flags": fp, "missed": fn, "clear": tn,
            "flag_threshold": FLAG_THRESHOLD, "wrong_threshold": WRONG_THRESHOLD}


@router.get("/audit")
def audit():
    main = _main()
    _, manifest_sha = main.frozen_checkpoint_hashes()
    with _LOCK:
        cached = _AUDIT_CACHE.get(manifest_sha)
    if cached:
        for m in main.registry_ids():
            load_verified(m)   # hashes the file again, so a cached answer still notices a changed checkpoint
        return cached
    rows = [audit_record(m) for m in sorted(main.registry_ids())]
    out = {"method": "label-free: |residual linear slope at the origin|, read from the weights",
           "scoring": "tangent stiffness of each regime is used only to score the flag",
           "manifest_sha256": manifest_sha, "rows": rows, "summary": audit_summary(rows)}
    with _LOCK:
        _AUDIT_CACHE.clear()
        _AUDIT_CACHE[manifest_sha] = out
    return out


# ----------------------------------------------------------------------------- stream
class _PriorOnly(torch.nn.Module):
    """The model's known-physics term alone, used as the physics-only comparison."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, state, edges):
        _, prior, _ = self.net.forces(state, edges)
        a = torch.zeros_like(state[:, 0, :])
        i, j = edges[:, 0], edges[:, 1]
        a.index_add_(1, i, prior)
        a.index_add_(1, j, -prior)
        return torch.stack([state[:, 1, :], a], dim=1)


def _traj_stats(net, states: torch.Tensor, edges: torch.Tensor, dt: float, rows: range):
    """Per-trajectory one-step error, physics-only error, residual share and 50-step forecast error."""
    out = {"one_step": [], "physics_only": [], "share": [], "forecast": []}
    prior_only = _PriorOnly(net) if net.k is not None else None
    with torch.no_grad():
        for i in rows:
            x = states[i]
            s, t = x[:-1], x[1:]
            pred = rk4(net, s, edges, dt)
            out["one_step"].append(float(((pred - t) ** 2).mean().sqrt()))
            if prior_only is not None:
                pp = rk4(prior_only, s, edges, dt)
                out["physics_only"].append(float(((pp - t) ** 2).mean().sqrt()))
            else:
                out["physics_only"].append(None)
            _, prior, resid = net.forces(s, edges)
            known, learned = prior.abs().mean(), resid.abs().mean()
            out["share"].append(float(learned / (known + learned + 1e-12)))
            roll = rollout(net, x[:1], edges, dt, FORECAST_STEPS)[0]
            out["forecast"].append(float(((roll - x[:FORECAST_STEPS + 1]) ** 2).mean().sqrt()))
    return out


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if np.std(ra) == 0 or np.std(rb) == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


@router.get("/stream")
def stream(model_id: str = Query(..., pattern=STREAM_ID),
           shift_split: str = Query("ood_energy"), n: int = Query(20, ge=5, le=40)):
    if shift_split not in SHIFT_SPLITS:
        raise HTTPException(422, "unknown shift split")
    regime = model_id.split("-")[0]
    started = time.perf_counter()
    if gauge_models.is_gauge_id(model_id):
        net, row = gauge_models.load(model_id)
        read = lambda split: load_gauge_split(row, split)  # noqa: E731
    else:
        net, _ = load_verified(model_id)
        read = lambda split: load_split(regime, split)  # noqa: E731
    val, edges_v, dt_v = read("val")
    base = _traj_stats(net, val, edges_v, dt_v, range(val.shape[0]))["one_step"]
    logs = np.log10(np.maximum(base, 1e-12))
    mu, sd = float(logs.mean()), float(max(logs.std(ddof=1), 1e-3))
    seq = []
    for split in ("test", shift_split):
        states, edges, dt = read(split)
        st = _traj_stats(net, states, edges, dt, range(min(n, states.shape[0])))
        for i in range(len(st["one_step"])):
            seq.append({"split": split, "trajectory": i, "one_step_rmse": st["one_step"][i],
                        "physics_only_rmse": st["physics_only"][i], "residual_share": st["share"][i],
                        "forecast_rmse_50": st["forecast"][i]})
    for k, p in enumerate(seq):
        p["index"] = k
        p["z"] = (math.log10(max(p["one_step_rmse"], 1e-12)) - mu) / sd
        p["alarm"] = p["z"] > ALARM_Z
    healthy = [p for p in seq if p["split"] == "test"]
    shifted = [p for p in seq if p["split"] == shift_split]
    first = next((p["index"] for p in shifted if p["alarm"]), None)
    forecast = np.array([p["forecast_rmse_50"] for p in seq])
    zs = np.array([p["z"] for p in seq])
    mean = lambda xs: float(np.mean(xs)) if len(xs) else None
    summary = {"healthy_count": len(healthy), "shifted_count": len(shifted),
               "false_alarms": sum(p["alarm"] for p in healthy), "detections": sum(p["alarm"] for p in shifted),
               "first_alarm_after_shift": None if first is None else first - len(healthy),
               "healthy_forecast_rmse_50": mean([p["forecast_rmse_50"] for p in healthy]),
               "shifted_forecast_rmse_50": mean([p["forecast_rmse_50"] for p in shifted]),
               "healthy_one_step": mean([p["one_step_rmse"] for p in healthy]),
               "shifted_one_step": mean([p["one_step_rmse"] for p in shifted]),
               "z_forecast_spearman": _spearman(zs, forecast),
               "shifted_residual_share": mean([p["residual_share"] for p in shifted]),
               "healthy_residual_share": mean([p["residual_share"] for p in healthy])}
    return {"model_id": model_id, "regime": regime, "shift_split": shift_split,
            "baseline": {"split": "val", "log10_mean": mu, "log10_sd": sd, "alarm_z": ALARM_Z,
                         "limit_one_step_rmse": 10 ** (mu + ALARM_Z * sd), "trajectories": int(val.shape[0])},
            "points": seq, "summary": summary,
            "note": "The alarm limit comes from validation only. Healthy and shifted blocks are read from saved splits, in that order.",
            "compute_ms": round((time.perf_counter() - started) * 1000, 1)}


# ----------------------------------------------------------------------------- telemetry
class Telemetry:
    def __init__(self):
        self.lock = threading.Lock()
        self.recent: deque = deque(maxlen=400)
        self.by_route: dict = defaultdict(lambda: {"count": 0, "errors": 0, "ms": deque(maxlen=500)})
        self.total = 0
        self.errors = 0

    def record(self, route: str, method: str, status: int, ms: float):
        with self.lock:
            self.total += 1
            bad = status >= 500
            self.errors += int(bad)
            row = self.by_route[(method, route)]
            row["count"] += 1
            row["errors"] += int(bad)
            row["ms"].append(ms)
            self.recent.append({"t": time.time(), "route": route, "method": method, "status": status, "ms": ms})

    def snapshot(self):
        def pct(xs, q):
            return float(np.percentile(xs, q)) if xs else None
        with self.lock:
            routes = [{"method": m, "route": r, "count": v["count"], "errors": v["errors"],
                       "p50_ms": pct(list(v["ms"]), 50), "p95_ms": pct(list(v["ms"]), 95),
                       "max_ms": max(v["ms"]) if v["ms"] else None}
                      for (m, r), v in self.by_route.items()]
            recent = list(self.recent)[-60:]
            total, errors = self.total, self.errors
        routes.sort(key=lambda r: -r["count"])
        return {"started_at": datetime.fromtimestamp(_STARTED, timezone.utc).isoformat(),
                "uptime_s": round(time.time() - _STARTED, 1), "total_requests": total, "server_errors": errors,
                "error_rate": (errors / total) if total else 0.0, "routes": routes,
                "recent": [{"ms": r["ms"], "route": r["route"], "status": r["status"]} for r in recent],
                "scope": "In memory for this API process only. It resets when the API restarts."}


TELEMETRY = Telemetry()


class TelemetryMiddleware:
    """Pure ASGI middleware, so streamed (server-sent event) responses are not buffered."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"].startswith("/api/monitor/telemetry"):
            return await self.app(scope, receive, send)
        started = time.perf_counter()
        status = {"code": 500}

        async def wrapped(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)
        try:
            await self.app(scope, receive, wrapped)
        finally:
            route = getattr(scope.get("route"), "path", None) or scope["path"]
            TELEMETRY.record(route, scope["method"], status["code"], (time.perf_counter() - started) * 1000)


@router.get("/telemetry")
def telemetry():
    return TELEMETRY.snapshot()
