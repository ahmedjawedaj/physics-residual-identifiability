"""Write a SYNTHETIC stand-in rig dataset so the validator and its tests can run.

The manifest says origin = synthetic_demo. The validator accepts the structure and
refuses to call it D4 evidence. Never describe this output as measured data.

Usage: python physical_rig/make_demo_rig.py OUT_DIR
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
(OUT / "trials").mkdir(parents=True, exist_ok=True)
(OUT / "calibration").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
DT, N_REST, N_TOTAL, NOISE = 0.01, 100, 600, 0.0005

springs = {"S1": (40.0, 40.0), "S2": (60.0, 60.0), "S3": (80.0, 80.0)}
masses = {"M1": (0.5, 0.5), "M2": (0.5, 0.8)}
disps = [0.01, 0.02, 0.03]
c_damp = 0.4
k_c = 25.0


def simulate(k1, k2, m1, m2, x0):
    K = np.array([[-(k1 + k_c) / m1, k_c / m1], [k_c / m2, -(k2 + k_c) / m2]])
    C = np.array([[-c_damp / m1, 0], [0, -c_damp / m2]])
    A = np.block([[np.zeros((2, 2)), np.eye(2)], [K, C]])
    w, V = np.linalg.eig(A)
    Vi = np.linalg.inv(V)
    s0 = np.array([x0, 0, 0, 0], dtype=float)
    out = []
    for i in range(N_TOTAL - N_REST):
        s = (V @ np.diag(np.exp(w * i * DT)) @ Vi @ s0).real
        out.append(s[:2])
    return np.array(out)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


trials = []
n = 0
for si, (sname, (k1, k2)) in enumerate(springs.items()):
    for mname, (m1, m2) in masses.items():
        for di, x0 in enumerate(disps):
            traj = simulate(k1, k2, m1, m2, x0)
            for rep in range(1, 7):
                n += 1
                held = rep >= 5
                hold = np.tile([x0, 0.0], (N_REST, 1))
                xs = np.vstack([hold, traj]) + rng.normal(0, NOISE, (N_TOTAL, 2))
                tt = np.arange(N_TOTAL) * DT
                f = OUT / "trials" / ("T%03d.csv" % n)
                with open(f, "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["t", "x1", "x2", "tracking_conf", "missing"])
                    for i in range(N_TOTAL):
                        w.writerow(["%.6f" % tt[i], "%.7f" % xs[i, 0], "%.7f" % xs[i, 1], "1.0", "0"])
                trials.append({
                    "id": "T%03d" % n, "session": "SH" if held else ("SD1" if rep <= 2 else "SD2"),
                    "spring_config": sname, "mass_config": mname, "displacement_m": x0, "repeat": rep,
                    "file": "trials/T%03d.csv" % n, "sha256": sha(f), "usable": True, "rest_segment": [0, N_REST],
                })

cal = []
for ph, when in (("before", "2026-12-01T09:00:00+00:00"), ("after", "2026-12-12T18:00:00+00:00")):
    f = OUT / "calibration" / ("cal_%s.csv" % ph)
    f.write_text("known_m,measured_m\n0.0,0.0\n0.05,0.0501\n0.10,0.0999\n")
    cal.append({"id": "C_" + ph, "phase": ph, "recorded_at": when, "scale_m_per_unit": 1.0, "timestamp_offset_s": 0.0, "residual_rms": 0.0001, "file": "calibration/" + f.name})

manifest = {
    "origin": "synthetic_demo",
    "note": "Synthetic stand-in. Not measured data. Exists to test the validator.",
    "apparatus": {"description": "two coupled masses, simulated", "n_masses": 2,
                  "spring_configs": [{"id": k, "k_nominal_N_per_m": v[0]} for k, v in springs.items()],
                  "mass_configs": [{"id": k, "masses_kg": list(v)} for k, v in masses.items()]},
    "sensors": [{"name": "cam_x1", "type": "camera tracking", "model": "demo", "resolution": 1e-4, "sample_rate_hz": 100, "declared_noise_std": NOISE, "unit": "m"}],
    "calibration": cal,
    "freeze": {"model_manifest_sha256": "0" * 64, "frozen_at": "2026-12-05T12:00:00+00:00", "statement": "demo placeholder"},
    "sessions": [
        {"id": "SD1", "role": "dev", "recorded_at": "2026-12-02T10:00:00+00:00"},
        {"id": "SD2", "role": "dev", "recorded_at": "2026-12-03T10:00:00+00:00"},
        {"id": "SH", "role": "heldout", "recorded_at": "2026-12-10T10:00:00+00:00"},
    ],
    "trials": trials,
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
print("wrote", len(trials), "synthetic trials to", OUT)
