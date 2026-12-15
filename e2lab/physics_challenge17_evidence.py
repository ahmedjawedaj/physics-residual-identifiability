"""Immutable artifact inventory and raw-metric verification for Phase 17."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MANIFEST = "EVIDENCE_MANIFEST.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory(root: Path) -> list[dict]:
    return [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != MANIFEST]


def run(root: Path, create: bool = False) -> dict:
    root = Path(root)
    path = root / MANIFEST
    if create:
        if path.exists():
            raise ValueError("immutable evidence manifest already exists")
        path.write_text(json.dumps({"protocol": "PHYSICS_CHALLENGE17_V1", "artifacts": inventory(root)}, indent=2))
    manifest = json.loads(path.read_text())
    current = inventory(root)
    if manifest["protocol"] != "PHYSICS_CHALLENGE17_V1" or current != manifest["artifacts"]:
        raise ValueError("evidence artifact missing, added or changed")
    rows = json.loads((root / "ALL_RESULTS.json").read_text())
    max_delta = 0.0
    for row in rows:
        p = root / "predictions" / str(row["draw"]) / row["split"] / f'{row["method"]}.npz'
        with np.load(p, allow_pickle=False) as z:
            prediction, reference = z["prediction"], z["reference"]
            if prediction.shape != reference.shape or not np.isfinite(prediction).all():
                raise ValueError(f"invalid prediction {p}")
            error = prediction[:, -1, 0] - reference[:, -1, 0]
            rmse = float(np.sqrt(np.mean(error ** 2)))
            max_delta = max(max_delta, abs(rmse - row["position_rmse_50"]))
            if abs(rmse - row["position_rmse_50"]) > 1e-6:
                raise ValueError(f"raw prediction metric mismatch {p}")
    if len(rows) != 360:
        raise ValueError("incomplete evaluation matrix")
    return {"status": "verified", "artifacts": len(current), "raw_metric_records": len(rows),
            "maximum_rmse_recomputation_delta": max_delta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--create", action="store_true")
    a = parser.parse_args()
    print(json.dumps(run(a.root, a.create), indent=2))
