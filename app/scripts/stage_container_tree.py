#!/usr/bin/env python3
"""Replay .dockerignore into a scratch tree and boot the API from it, without Docker.

It copies exactly the files the Docker build context would contain, starts the FastAPI app from that tree and
calls every read endpoint plus one real run. It fails when an endpoint that works in the full project fails in the
slim tree, which means .dockerignore dropped a file the API needs.

    python app/scripts/stage_container_tree.py [--dest DIR] [--keep]
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def rules() -> list[tuple[bool, str]]:
    out = []
    for line in (ROOT / ".dockerignore").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append((line.startswith("!"), line.lstrip("!")))
    return out


def stage(dest: Path) -> int:
    include = [p for neg, p in rules() if neg]
    exclude = [p for neg, p in rules() if not neg and p != "*"]
    copied = 0
    for pattern in include:
        for hit in glob.glob(str(ROOT / pattern), recursive=True):
            src = Path(hit)
            files = [src] if src.is_file() else [f for f in src.rglob("*") if f.is_file()]
            for f in files:
                rel = f.relative_to(ROOT).as_posix()
                if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, pat + "/*") or fnmatch.fnmatch(rel, "*/" + pat) or fnmatch.fnmatch(rel, pat.replace("**/", "*")) for pat in exclude):
                    continue
                if (rel.startswith("app/backend/runs/")):
                    continue
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copy2(f, target)
                    copied += 1
    return copied


CHECK = r'''
import json, sys
from fastapi.testclient import TestClient
from app.backend import main
c = TestClient(main.app)
results = []
def get(path, expect=200):
    r = c.get(path); results.append((path, r.status_code, expect)); return r
get("/api/health"); get("/api/regimes"); get("/api/models")
for p in ("phase14", "phase15", "phase16", "phase17", "phase18"): get(f"/api/research/studies/{p}")
for r in ("R0", "R1", "R2", "R3"): get(f"/api/research/original/{r}")
get("/api/research/phase21"); get("/api/research/phase22"); get("/api/research/phase22/lab?setting=tuned&regime=R2&method=M5&k_init=0.3"); get("/api/research/official"); get("/api/research/d1"); get("/api/registry/runs")
models = c.get("/api/models").json()["models"]
m = next(x for x in models if x["regime"] == "R2" and x["variant"] == "M2")
run = c.post("/api/runs", json={"regime": "R2", "model_id": m["id"], "split": "ood_energy", "sample_index": 0, "horizon": 30})
results.append(("POST /api/runs", run.status_code, 200))
rid = run.json()["run_id"]
get(f"/api/runs/{rid}/verify"); get(f"/api/runs/{rid}/bundle")
get("/api/monitor/audit"); get("/api/gauge/audit"); get("/api/monitor/stream?model_id=R2-M5-d301009-k10&shift_split=ood_topology&n=5")
gauge = c.get("/api/gauge/models").json()["models"]
results.append(("gauge models listed", len(gauge), 200))
for split in ("test", "ood_energy", "ood_size", "ood_topology"):
    for g in [x for x in gauge if x["variant"] == "M5" and x["draw"] in (301000, 301009)]:
        run = c.post("/api/runs", json={"regime": g["regime"], "model_id": g["id"], "split": split, "sample_index": 1, "horizon": 10})
        results.append((f"POST /api/runs {g['id']} {split}", run.status_code, 200))
get(f"/api/runs/{run.json()['run_id']}/verify")
bad = [(p, got, want) for p, got, want in results if got != want]
print(json.dumps({"checked": len(results), "failed": bad}))
sys.exit(1 if bad else 0)
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest) if a.dest else Path(tempfile.mkdtemp(prefix="physcope_ctx_"))
    if dest.exists() and any(dest.iterdir()):
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    n = stage(dest)
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"staged {n} files, {size / 1e6:.1f} MB into {dest}")
    runs = Path(tempfile.mkdtemp(prefix="physcope_runs_"))
    env = {**os.environ, "PHYSCOPE_RUNS_DIR": str(runs), "PYTHONPATH": str(dest)}
    proc = subprocess.run([sys.executable, "-c", CHECK], cwd=dest, env=env, capture_output=True, text=True)
    print(proc.stdout.strip()[-1500:] or proc.stderr.strip()[-1500:])
    shutil.rmtree(runs, ignore_errors=True)
    if not a.keep:
        shutil.rmtree(dest, ignore_errors=True)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
