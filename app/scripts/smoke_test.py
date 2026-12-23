#!/usr/bin/env python3
"""End-to-end smoke test for a running PhyScope stack (standard library only).

It fails when the frontend serves a page but cannot reach a working API, which a plain HTTP 200
check would miss. Run it against a live API and frontend:

    python app/scripts/smoke_test.py --api http://127.0.0.1:8012 --frontend http://127.0.0.1:3001
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import urllib.error
import urllib.request
import zipfile

REQUEST = {"regime": "R2", "split": "test", "sample_index": 0, "horizon": 50}
MODELS = ("R2-M0-s11", "R2-M2-s11", "R2-M4-s11")
GAUGE_MODELS = ("R2-M2-d301000", "R2-M5-d301000", "R2-M5-d301000-k10")   # Phase 22 lane, its own data draw and manifest
results: list[tuple[bool, str, str]] = []


def record(ok: bool, name: str, detail: str = "") -> bool:
    results.append((ok, name, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return ok


def fetch(url: str, body: dict | None = None, timeout: float = 60.0) -> tuple[int, bytes]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        return 0, str(exc).encode()


def rmse(a: list, b: list) -> float:
    flat = [(x - y) ** 2 for ra, rb in zip(a, b) for x, y in zip(ra, rb)]
    return math.sqrt(sum(flat) / len(flat))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8012")
    parser.add_argument("--frontend", default="http://127.0.0.1:3001")
    args = parser.parse_args()
    api, fe = args.api.rstrip("/"), args.frontend.rstrip("/")

    status, body = fetch(f"{api}/api/health")
    health = json.loads(body) if status == 200 else {}
    record(status == 200 and health.get("status") == "ok", "API health is ok", json.dumps(health)[:160] or body.decode()[:160])
    record(health.get("models_available") == 60 and health.get("frozen_checkpoints") == 60,
           "60 approved checkpoints, 60 frozen manifest entries")
    record(health.get("gauge_models_available") == 200, "200 gauge models listed in their own manifest")

    status, body = fetch(f"{fe}/")
    record(status == 200 and b"PHYSCOPE" in body, "frontend page loads")
    pstatus, pbody = fetch(f"{fe}/api/health")
    proxied = json.loads(pbody) if pstatus == 200 else {}
    record(pstatus == 200 and proxied.get("status") == "ok" and proxied.get("checkpoint_manifest_sha256") == health.get("checkpoint_manifest_sha256"),
           "frontend reaches the same API through its proxy", f"HTTP {pstatus}")
    if not (pstatus == 200 and proxied):
        print("The frontend is up but cannot reach a working API. Stopping before the run checks.")
        return 1

    runs = {}
    for model in MODELS:
        status, body = fetch(f"{fe}/api/runs", {**REQUEST, "model_id": model})
        if not record(status == 200, f"run {model} through the frontend proxy", f"HTTP {status}"):
            print(body.decode()[:300]); continue
        runs[model] = json.loads(body)
    if len(runs) != len(MODELS):
        return 1

    for model, run in runs.items():
        t = run["trajectory"]
        recomputed = rmse(t["prediction"]["position"], t["reference"]["position"])
        record(abs(recomputed - run["metrics"]["position_rmse"]) < 1e-9, f"{model} position RMSE recomputed from returned arrays",
               f"reported {run['metrics']['position_rmse']:.6g}, recomputed {recomputed:.6g}")
        v = run["verification"]
        record(v["checkpoint_matches_frozen_manifest"] and v["dataset_state_matches_frozen_manifest"], f"{model} checkpoint and dataset match frozen manifests")
        record(run["metrics"]["reference_parity_max_abs"] < 2e-5, f"{model} DOP853 reference agrees with saved data", f"{run['metrics']['reference_parity_max_abs']:.3g}")
        codes = [e["code"] for e in run["events"]]
        record(codes[-1] == "RUN_PERSISTED" and "CHECKPOINT_VERIFIED" in codes, f"{model} recorded events present", " > ".join(codes))

    refs = {json.dumps(r["trajectory"]["reference"]) for r in runs.values()}
    record(len(refs) == 1, "matched inputs: all models share one identical reference trajectory")
    hashes = {r["metadata"]["checkpoint_sha256"] for r in runs.values()}
    record(len(hashes) == len(MODELS), "models resolve to distinct checkpoints")

    gauge = {}
    for model in GAUGE_MODELS:
        status, body = fetch(f"{fe}/api/runs", {**REQUEST, "model_id": model})
        if record(status == 200, f"run {model} through the frontend proxy", f"HTTP {status}"):
            gauge[model] = json.loads(body)
    if len(gauge) != len(GAUGE_MODELS):
        return 1
    record(all(r["metadata"].get("family") == "phase22_gauge" and r["metadata"]["iterations"] == 180 for r in gauge.values()),
           "gauge runs carry their lane, draw and training budget")
    record(len({json.dumps(r["trajectory"]["reference"]) for r in gauge.values()}) == 1, "gauge models of one draw share one reference trajectory")
    record(all(r["metadata"]["dataset_sha256"] != runs[MODELS[0]]["metadata"]["dataset_sha256"] for r in gauge.values()),
           "gauge runs use their own data, not the original split")
    status, body = fetch(f"{fe}/api/runs/{gauge[GAUGE_MODELS[1]]['run_id']}/verify")
    record(status == 200 and json.loads(body).get("status") == "verified", "verify endpoint reproduces the M5 run")
    status, body = fetch(f"{fe}/api/gauge/audit")
    audit = json.loads(body) if status == 200 else {}
    record(status == 200 and audit["summary"]["models"] == 200 and not any(r["flagged"] for r in audit["rows"] if r["variant"] == "M5"),
           "gauge audit reads 200 models and M5 has no residual slope at rest")

    sample = runs[MODELS[1]]
    status, body = fetch(f"{fe}/api/runs/{sample['run_id']}")
    record(status == 200 and json.loads(body) == sample, "saved run equals the run just returned")
    status, body = fetch(f"{fe}/api/runs/{sample['run_id']}/verify")
    report = json.loads(body) if status == 200 else {}
    record(report.get("status") == "verified", "verify endpoint reproduces the run", f"max trajectory diff {report.get('max_abs_trajectory_difference')}")
    status, body = fetch(f"{fe}/api/runs/{sample['run_id']}/bundle")
    ok = status == 200
    if ok:
        z = zipfile.ZipFile(io.BytesIO(body))
        ok = all(hashlib.sha256(z.read(n)).hexdigest() == d for d, n in (l.split("  ") for l in z.read("SHA256SUMS").decode().splitlines()))
    record(ok, "evidence bundle downloads and its SHA256SUMS validate")
    status, _ = fetch(f"{fe}/api/runs/not-a-real-run")
    record(status == 404, "unknown run id is rejected with 404")

    failed = [r for r in results if not r[0]]
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
