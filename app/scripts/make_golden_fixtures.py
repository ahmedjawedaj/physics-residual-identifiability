"""Write golden fixtures for the PhyScope API and for the browser physics.

Run from the project root: python -m app.scripts.make_golden_fixtures [--check]
With --check it compares the stored fixtures with a fresh computation and exits non-zero on drift.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from app.backend import main

ROOT = Path(__file__).resolve().parents[2]
API_FIXTURE = ROOT / "tests" / "fixtures" / "physcope_golden.json"
TS_FIXTURE = ROOT / "tests" / "fixtures" / "ts_parity_golden.json"
API_CASES = [
    {"regime": "R0", "model_id": "R0-M0-s11", "split": "test", "sample_index": 0, "horizon": 50},
    {"regime": "R1", "model_id": "R1-M2-s22", "split": "test", "sample_index": 3, "horizon": 100},
    {"regime": "R2", "model_id": "R2-M2-s11", "split": "test", "sample_index": 0, "horizon": 50},
    {"regime": "R2", "model_id": "R2-M4-s33", "split": "ood_energy", "sample_index": 5, "horizon": 80},
    {"regime": "R3", "model_id": "R3-M2-s11", "split": "ood_topology", "sample_index": 1, "horizon": 40},
    {"regime": "R3", "model_id": "R3-M1-s22", "split": "ood_size", "sample_index": 2, "horizon": 60},
]
METRIC_KEYS = ["position_rmse", "velocity_rmse", "joint_rmse", "final_position_rmse", "energy_drift_reference", "energy_drift_predicted"]


def api_golden():
    out = []
    for case in API_CASES:
        rec = main.compute(main.RunRequest(**case), "0" * 32)
        pred = np.asarray(rec["trajectory"]["prediction"]["position"])
        ref = np.asarray(rec["trajectory"]["reference"]["position"])
        out.append({"request": case, "metrics": {k: rec["metrics"][k] for k in METRIC_KEYS}, "fitted_k": rec["metrics"]["fitted_k"],
                    "checkpoint_sha256": rec["metadata"]["checkpoint_sha256"], "dataset_sha256": rec["metadata"]["dataset_sha256"],
                    "prediction_position_last": pred[-1].tolist(), "reference_position_last": ref[-1].tolist(),
                    "prediction_position_sum_abs": float(np.abs(pred).sum()), "frames": int(pred.shape[0])})
    return {"tolerance_metrics": 1e-6, "tolerance_frames": 1e-5, "cases": out}


def ts_golden():
    """Reference solutions of the sandbox oscillators from scipy DOP853, for the TypeScript integrator to match."""
    cases = []
    base = {"mass": 1.2, "stiffness": 6.0, "gravity": 9.81, "length": 1.15}
    specs = [("spring", 0.0, 0.75, 0.3), ("spring", 0.18, 0.75, 0.3), ("spring", 2 * np.sqrt(6.0 * 1.2), 0.75, 0.3), ("spring", 4.0, 0.75, 0.3),
             ("pendulum", 0.0, 0.2, 0.0), ("pendulum", 0.05, 1.4, 0.0), ("pendulum", 0.0, 2.4, 0.0)]
    for mode, c, q0, v0 in specs:
        p = {**base, "damping": float(c)}

        def f(t, y):
            q, v = y
            a = (-p["stiffness"] * q - p["damping"] * v) / p["mass"] if mode == "spring" else \
                -(p["gravity"] / p["length"]) * np.sin(q) - (p["damping"] / p["mass"]) * v
            return [v, a]
        t = np.arange(0, 600 + 1) / 120.0  # 5 seconds at DT = 1/120
        sol = solve_ivp(f, (t[0], t[-1]), [q0, v0], t_eval=t, method="DOP853", rtol=1e-12, atol=1e-13)
        cases.append({"mode": mode, "params": p, "q0": q0, "v0": v0, "samples": [0, 60, 120, 240, 360, 480, 600],
                      "q": [float(sol.y[0][i]) for i in (0, 60, 120, 240, 360, 480, 600)],
                      "v": [float(sol.y[1][i]) for i in (0, 60, 120, 240, 360, 480, 600)]})
    return {"dt": 1 / 120, "tolerance": 1e-6, "cases": cases}


def main_():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    api, ts = api_golden(), ts_golden()
    if a.check:
        old = json.loads(API_FIXTURE.read_text())
        worst = 0.0
        for new_c, old_c in zip(api["cases"], old["cases"]):
            for k in METRIC_KEYS:
                worst = max(worst, abs(new_c["metrics"][k] - old_c["metrics"][k]))
        print(json.dumps({"worst_metric_difference": worst, "tolerance": old["tolerance_metrics"]}))
        sys.exit(0 if worst <= old["tolerance_metrics"] else 1)
    API_FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    API_FIXTURE.write_text(json.dumps(api, indent=1))
    TS_FIXTURE.write_text(json.dumps(ts, indent=1))
    print("wrote", API_FIXTURE.name, TS_FIXTURE.name)


if __name__ == "__main__":
    main_()
