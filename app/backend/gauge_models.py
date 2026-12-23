"""Gauge lane: Phase 22 models (M2, M4 and the gauge-fixed M5) that PhyScope can run live.

These 200 models are kept apart from the original 60 checkpoints. They were trained on other data draws and with 180
iterations instead of 160, so they have their own manifest (runs/phase22/APP_MODELS.json, made by
app/scripts/build_gauge_manifest.py), their own ids (R1-M5-d301000, or R1-M5-d301000-k10 for the k learning rate x10
setting) and their own audit. Nothing here reads or changes results/run_manifest.json.

M5 needs care when it is loaded. Its weights have the same names and shapes as M2, so the plain M2 class would accept
them without an error and skip the step that removes a(0, 0). Every load therefore goes through e2lab.phase22_gauge.build
and is then checked against the fitted k and residual slope recorded when the model was evaluated.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import threading
from pathlib import Path

import torch
from fastapi import APIRouter, HTTPException

from e2lab.phase22_gauge import GaugeFixedDynamics, build, effective

PROJECT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT / "runs" / "phase22" / "APP_MODELS.json"
FAMILY = "phase22_gauge"
ID = re.compile(r"^R[0-3]-(M[245]-d3010\d\d|M[25]-d3010\d\d-k10)$")
FITTED_K_TOLERANCE = 1e-5
SLOPE_TOLERANCE = 1e-3     # far below the slope an M5 file shows if it is loaded as M2
PUBLIC = ("id", "regime", "variant", "setting", "draw", "seed", "k_init", "n_train", "iterations", "penalty", "k_lr_mult",
          "fitted_k", "k_eff", "residual_slope", "best_val_mse", "test_position_rmse_50")

router = APIRouter(prefix="/api/gauge", tags=["gauge"])
_LOCK = threading.Lock()
_MANIFESTS: dict = {}
_NETS: dict = {}
_AUDITS: dict = {}


def is_gauge_id(model_id: str | None) -> bool:
    return isinstance(model_id, str) and ID.fullmatch(model_id) is not None


def _parse(raw: bytes) -> dict:
    """Read the manifest and refuse one that has the wrong shape, so a bad file cannot surface later as a server error."""
    try:
        data = json.loads(raw)
        needed = {*PUBLIC, "sha256", "path"}
        if not data["models"] or any(not needed <= m.keys() or not is_gauge_id(m["id"]) for m in data["models"]):
            raise ValueError("incomplete model row")
        if any({"path", "files"} - data["datasets"][str(m["draw"])].keys() for m in data["models"]):
            raise ValueError("incomplete dataset row")
        if not all(isinstance(data[k], t) for k, t in (("id", str), ("note", str), ("selection_rule", str), ("settings", dict))):
            raise ValueError("incomplete header")
        data["by_id"] = {m["id"]: m for m in data["models"]}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(409, "gauge model manifest is not readable") from None
    return data


def manifest() -> tuple[dict, str]:
    """The gauge manifest and its hash. The file is compared with the hash written next to it on every call."""
    side = MANIFEST.with_suffix(".sha256")
    if not MANIFEST.is_file() or not side.is_file():
        raise HTTPException(503, "gauge model manifest unavailable")
    raw = MANIFEST.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if side.read_bytes().split()[:1] != [digest.encode()]:
        raise HTTPException(409, "gauge model manifest does not match its recorded hash")
    with _LOCK:
        if digest not in _MANIFESTS:
            data = _parse(raw)
            _MANIFESTS.clear()
            _MANIFESTS[digest] = data
        return _MANIFESTS[digest], digest


def entry(model_id: str) -> tuple[dict, str]:
    data, digest = manifest()
    row = data["by_id"].get(model_id)
    if row is None:
        raise HTTPException(404, "approved checkpoint unavailable")
    return row, digest


def dataset(row: dict, split: str) -> dict:
    """Path and expected hashes of one saved split of the data draw the model was evaluated on."""
    draw = manifest()[0]["datasets"][str(row["draw"])]
    name = f"{row['regime']}_{split}"
    if name not in draw["files"]:
        raise HTTPException(404, "dataset split unavailable")
    return {"path": PROJECT / draw["path"] / f"{name}.npz", **draw["files"][name]}


def checkpoint_bytes(row: dict) -> bytes:
    path = PROJECT / row["path"]
    if not path.is_file():
        raise HTTPException(404, "approved checkpoint unavailable")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise HTTPException(409, "checkpoint does not match the frozen manifest")
    return data


def load_network(row: dict, data: bytes) -> torch.nn.Module:
    """Build the right class for the method, load the verified bytes, and check the result against the stored evaluation."""
    ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if ck["variant"] != row["variant"]:
        raise HTTPException(409, "checkpoint variant mismatch")
    net = build(ck["variant"], ck["k_init"], ck["hidden"]).eval()
    net.load_state_dict(ck["weights"])
    check_network(row, net)
    return net


def check_network(row: dict, net: torch.nn.Module) -> None:
    if (row["variant"] == "M5") != isinstance(net, GaugeFixedDynamics):
        raise HTTPException(409, "checkpoint was loaded with the wrong model class")
    if (abs(float(net.k.detach()) - row["fitted_k"]) > FITTED_K_TOLERANCE
            or abs(effective(net)["residual_linear_slope"] - row["residual_slope"]) > SLOPE_TOLERANCE):
        raise HTTPException(409, "loaded model does not reproduce its stored stiffness")


def load(model_id: str) -> tuple[torch.nn.Module, dict]:
    """Verified network for read-only use (audit and stream). Bytes are hashed on every call, the parsed network is cached."""
    row, _ = entry(model_id)
    data = checkpoint_bytes(row)
    key = (model_id, row["sha256"])
    with _LOCK:
        if key in _NETS:
            return _NETS[key], row
    net = load_network(row, data)
    with _LOCK:
        _NETS[key] = net
    return net, row


def run_metadata(row: dict) -> dict:
    return {"family": FAMILY, "setting": row["setting"], "draw": row["draw"], "iterations": row["iterations"],
            "k_init": row["k_init"], "k_lr_mult": row["k_lr_mult"], "penalty": row["penalty"]}


def available() -> int:
    """How many listed gauge models have their file on disk. 0 when the lane is missing or refused, which never affects the original lane."""
    try:
        return sum((PROJECT / m["path"]).is_file() for m in manifest()[0]["models"])
    except (HTTPException, OSError):
        return 0


@router.get("/models")
def models():
    data, digest = manifest()
    return {"id": data["id"], "note": data["note"], "selection_rule": data["selection_rule"], "settings": data["settings"],
            "manifest_sha256": digest, "models": [{**{k: m[k] for k in PUBLIC}, "checkpoint_sha256": m["sha256"]} for m in data["models"]]}


def fresh_seed_ratios() -> dict:
    """M5 error over M2 error at the x10 setting from the stored five-fresh-seed follow-up (R1 and R2 only). Empty if unavailable."""
    from . import research  # late import, only needed for the audit page
    try:
        tests = research._checked("ANALYSIS_EXT")["data"]["F_fresh_seeds"]["tests_exploratory"]
        return {r: math.exp(next(t["mean_difference"] for t in tests if t["test"].startswith(f"M5 minus M2 {r} test lr=0.012 k_lr x10")))
                for r in ("R1", "R2")}
    except (HTTPException, KeyError, StopIteration, OSError, ValueError):
        return {}


def _group(rows: list[dict]) -> dict:
    n = len(rows)
    mean = lambda key: sum(r[key] for r in rows) / n  # noqa: E731
    return {"setting": rows[0]["setting"], "regime": rows[0]["regime"], "variant": rows[0]["variant"], "models": n,
            "mean_reported_k": mean("reported_k"), "mean_residual_slope": mean("residual_slope"), "mean_k_eff": mean("k_eff"),
            "tangent_stiffness": rows[0]["tangent_stiffness"], "reported_wrong": sum(r["reported_wrong"] for r in rows),
            "effective_wrong": sum(r["effective_wrong"] for r in rows), "flagged": sum(r["flagged"] for r in rows),
            "geomean_test_position_rmse_50": math.exp(sum(math.log(r["test_position_rmse_50"]) for r in rows) / n)}


@router.get("/audit")
def audit():
    """Same label-free audit as the original fleet, on the gauge models, with one summary row per setting, regime and method."""
    from . import monitor  # late import: monitor uses this module for the stream
    data, digest = manifest()
    with _LOCK:
        cached = _AUDITS.get(digest)
    if cached:
        for m in data["models"]:
            checkpoint_bytes(m)   # a cached answer must still notice a model file that changed since
        return cached
    rows = []
    for m in data["models"]:
        net, row = load(m["id"])
        rec = monitor.score(net, row["regime"], row["variant"])
        rows.append({"id": m["id"], "regime": row["regime"], "variant": row["variant"], "seed": row["seed"], "draw": row["draw"],
                     "setting": row["setting"], **rec, "matches_frozen_manifest": True, "test_position_rmse_50": row["test_position_rmse_50"]})
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["setting"], r["regime"], r["variant"]), []).append(r)
    out = {"method": "label-free: |residual linear slope at the origin|, read from the weights",
           "scoring": "tangent stiffness of each regime is used only to score the flag",
           "blind_spot": "This audit reads the residual slope only at rest, and M5 fixes that slope at zero, so it can never flag M5. Away from "
                         "rest the residual can still make up part of a stiffness that k has not reached.",
           "fresh_seed_error_ratio": fresh_seed_ratios(),
           "note": data["note"], "settings": data["settings"], "manifest_sha256": digest, "rows": rows,
           "summary": monitor.audit_summary(rows), "groups": [_group(v) for _, v in sorted(cells.items())]}
    with _LOCK:
        _AUDITS.clear()
        _AUDITS[digest] = out
    return out
