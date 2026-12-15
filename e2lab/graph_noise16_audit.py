"""Integrity, duplicate, noise, and cross-solver checks for graph_noise16."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .extended_graph_pilot import digest, frozen
from .graph_noise16 import PROTOCOL, SPLITS
from .physics import field


def run(root: Path) -> dict:
    root = Path(root)
    if json.loads((root / "FROZEN_PROTOCOL.json").read_text()) != PROTOCOL:
        raise ValueError("protocol mismatch")
    seen_ids = set()
    largest = 0.0
    checks = 0
    noise_summary = {}
    for draw in PROTOCOL["dataset_seeds"]:
        parent = root / "draws" / str(draw)
        manifest = json.loads((parent / "DATA_MANIFEST.json").read_text())
        for split, count in SPLITS.items():
            item = manifest[split]
            data = parent / "data" / f"R2_{split}.npz"
            oracle = parent / "oracle" / f"R2_{split}.npz"
            if digest(data) != item["measured_sha256"] or digest(oracle) != item["oracle_sha256"]:
                raise ValueError("dataset hash mismatch")
            with np.load(data, allow_pickle=False) as z:
                observed, edges, ids = z["states"], z["edges"], list(map(str, z["ids"]))
            with np.load(oracle, allow_pickle=False) as z:
                truth, coeff, oracle_ids = z["reference"], z["coefficients"], list(map(str, z["ids"]))
            if ids != oracle_ids or len(ids) != count or observed.shape != truth.shape or observed.shape[1:3] != (201, 2):
                raise ValueError("shape or identifier mismatch")
            if not np.isfinite(observed).all() or not np.isfinite(truth).all():
                raise ValueError("nonfinite trajectories")
            for id_value in ids:
                if id_value in seen_ids:
                    raise ValueError("duplicate trajectory ID")
                seen_ids.add(id_value)
            noise = observed - truth
            noise_summary.setdefault(split, []).append(float(np.std(noise)))
            # Independently solve a representative trajectory using RK45.
            k, c, beta = coeff[0]
            t = np.linspace(0, 10, 201)
            ref = solve_ivp(lambda tt, y: field(tt, y, edges, k, c, beta, 0.0),
                            (0, 10), truth[0, 0].astype(np.float64).reshape(-1),
                            t_eval=t, method="RK45", rtol=1e-11, atol=1e-13)
            if not ref.success:
                raise ValueError("independent solver failed")
            difference = float(np.max(np.abs(ref.y.T.reshape(truth[0].shape) - truth[0])))
            largest = max(largest, difference)
            if difference > 2e-5:
                raise ValueError("solver mismatch")
            checks += 1
    report = {"protocol": PROTOCOL["id"], "unique_ids": len(seen_ids),
              "verified_files": checks * 2, "cross_solver_checks": checks,
              "max_cross_solver_abs_error": largest,
              "empirical_noise_sd_by_split": {k: float(np.mean(v)) for k, v in noise_summary.items()},
              "scope": "Synthetic reference agreement and data integrity, not physical validation."}
    frozen(root / "DATA_AUDIT.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(run(args.out), indent=2))
