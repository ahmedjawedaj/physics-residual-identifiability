"""Verify frozen shared-physics experiment files and raw RMSE values."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

NAME = "EVIDENCE_MANIFEST.json"


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def listing(root: Path):
    return [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != NAME]


def verify(root: Path, create=False):
    root = Path(root)
    path = root / NAME
    if create:
        if path.exists():
            raise ValueError("manifest already frozen")
        path.write_text(json.dumps({"protocol": "SHARED_PHYSICS18_V1", "artifacts": listing(root)}, indent=2))
    record = json.loads(path.read_text())
    inventory = listing(root)
    if record["protocol"] != "SHARED_PHYSICS18_V1" or record["artifacts"] != inventory:
        raise ValueError("artifact integrity mismatch")
    rows = json.loads((root / "ALL_RESULTS.json").read_text())
    if len(rows) != 120:
        raise ValueError("incomplete evaluation")
    maximum = 0.0
    for r in rows:
        p = root / "predictions" / str(r["draw"]) / r["split"] / f'{r["method"]}.npz'
        with np.load(p, allow_pickle=False) as z:
            pred, ref = z["prediction"], z["reference"]
            if pred.shape != ref.shape or not np.isfinite(pred).all():
                raise ValueError(f"bad array {p}")
            error = pred[:, -1, 0] - ref[:, -1, 0]
            rmse = float(np.sqrt(np.mean(error ** 2)))
            maximum = max(maximum, abs(rmse - r["position_rmse_50"]))
            if abs(rmse - r["position_rmse_50"]) > 1e-6:
                raise ValueError(f"metric mismatch {p}")
    return {"status": "verified", "artifacts": len(inventory), "prediction_records": len(rows),
            "maximum_rmse_difference": maximum}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    print(json.dumps(verify(args.root, args.create), indent=2))
