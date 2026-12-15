"""Graph pilot integrity and independent RK45 numerical reference audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .extended_graph_pilot import PROTOCOL, SPLITS, digest, frozen
from .physics import field


def run(root: Path, expected_protocol: dict = PROTOCOL) -> dict:
    root = Path(root)
    if json.loads((root / "FROZEN_PROTOCOL.json").read_text()) != expected_protocol:
        raise ValueError("protocol mismatch")
    manifest = json.loads((root / "data" / "manifest.json").read_text())
    oracle = json.loads((root / "oracle" / "coefficients.json").read_text())
    fingerprints = set()
    checks = []
    for split, count in SPLITS.items():
        path = root / "data" / f"R2_{split}.npz"
        info = manifest["splits"][split]
        if digest(path) != info["file_sha256"]:
            raise ValueError(f"dataset hash mismatch: {split}")
        with np.load(path, allow_pickle=False) as z:
            states, edges, ids = z["states"], z["edges"], list(map(str, z["ids"]))
        if len(states) != count or states.shape[1:3] != (201, 2):
            raise ValueError("invalid shape or count")
        if ids != oracle[split]["ids"] or len(ids) != len(set(ids)):
            raise ValueError("IDs mismatch or repeat")
        if not np.isfinite(states).all():
            raise ValueError("nonfinite states")
        for i, state in enumerate(states):
            token = hashlib.sha256(state[0].tobytes()).hexdigest()
            if token in fingerprints:
                raise ValueError("duplicate initial state across splits")
            fingerprints.add(token)
        t = np.linspace(0.0, 10.0, 201)
        for i in (0, min(5, count - 1)):
            k, c, beta = oracle[split]["coefficients_k_c_beta"][i]
            y0 = states[i, 0].astype(np.float64).reshape(-1)
            sol = solve_ivp(lambda tt, yy: field(tt, yy, edges, k, c, beta, 0.0),
                            (0.0, 10.0), y0, t_eval=t, method="RK45",
                            rtol=1e-11, atol=1e-13)
            if not sol.success:
                raise RuntimeError(sol.message)
            delta = sol.y.T.reshape(states[i].shape) - states[i]
            max_abs = float(np.max(np.abs(delta)))
            if max_abs > 2e-5:
                raise ValueError(f"cross-solver mismatch {split}/{i}: {max_abs}")
            checks.append({"split": split, "index": i, "max_abs_error": max_abs})
    report = {"protocol": expected_protocol["id"], "trajectories": len(fingerprints),
              "exact_duplicate_initial_states": 0, "cross_solver_checks": checks,
              "max_cross_solver_abs_error": max(x["max_abs_error"] for x in checks),
              "reference_methods": ["DOP853", "RK45"],
              "scope": "Synthetic solver agreement on 12 representative trajectories; no physical validation."}
    frozen(root / "DATA_AUDIT.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.out), indent=2))
