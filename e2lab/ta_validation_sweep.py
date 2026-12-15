"""Validation-selection study: penalty chosen on validation only, repeated over fresh optimizer seeds.

Protocol TA_VALSWEEP_V1 is written and hashed locally before any model is trained. The hash has no
outside timestamp, so this is a frozen protocol and not a pre-registration. The study is exploratory.

For each regime and fresh seed, M4 is trained at every penalty in LAMBDAS (0 is plain M2, because the
penalty only enters the loss). The penalty is selected by the lowest checkpoint validation MSE. Test and the
three out-of-distribution splits are evaluated for every trained model, and only the selected models enter
the headline numbers. Nothing is dropped.

Usage: python -m e2lab.ta_validation_sweep --root . [--workers 4]
"""
import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

PROTOCOL = {
    "id": "TA_VALSWEEP_V1",
    "status": "exploratory, frozen locally before training, no outside timestamp",
    "regimes": ["R0", "R1", "R2", "R3"],
    "seeds": [41, 42, 43, 44, 45],
    "lambdas": [0.0, 0.001, 0.01, 0.1, 1.0],
    "baseline": "M0 physics only, same seeds",
    "iterations": 160,
    "training": "e2lab.train.fit defaults (horizon 5, batch 40, lr 0.012, hidden 16)",
    "selection_rule": "per (regime, seed) the penalty with the lowest best_val_mse. Test splits are read only after training.",
    "splits": ["test", "ood_energy", "ood_size", "ood_topology"],
    "tangent_stiffness": {"R0": 1.0, "R1": 1.0, "R2": 1.0, "R3": 1.3},
    "physics_wrong_threshold": 0.10,
    "forecast_metric": "position RMSE at step 50 (q_rmse_50), also 10 and 200",
}


def protocol_hash():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()


def one_job(args):
    root, regime, variant, lam, seed = args
    import numpy as np
    import torch
    from .train import fit, read_split
    from .models import rollout
    out = Path(root) / "results" / "ta_validation_sweep" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{regime}_{variant}_lam{lam}_seed{seed}.json"
    if f.exists():
        return json.loads(f.read_text())
    model, info = fit(root, regime, variant, seed=seed, iterations=PROTOCOL["iterations"],
                      lambda_pen=lam, out=None)
    model.eval()
    rec = {"regime": regime, "variant": variant, "lambda": lam, "seed": seed,
           "best_iter": info["best_iter"], "validation_mse": info["best_val_mse"],
           "fitted_k": info["fitted_k"], "splits": {}}
    for split in PROTOCOL["splits"]:
        states, edges, dt = read_split(root, regime, split)
        with torch.no_grad():
            pred = rollout(model, states[:, 0], edges, dt, 200).numpy()
        truth = states.numpy()
        s = {}
        for h in (10, 50, 200):
            d = pred[:, :h + 1] - truth[:, :h + 1]
            s[f"q_rmse_{h}"] = float(np.sqrt(np.mean(d[:, -1, 0] ** 2)))
            s[f"v_rmse_{h}"] = float(np.sqrt(np.mean(d[:, -1, 1] ** 2)))
        rec["splits"][split] = s
    f.write_text(json.dumps(rec, indent=1))
    return rec


def run(root, workers):
    root = Path(root)
    d = root / "results" / "ta_validation_sweep"
    d.mkdir(parents=True, exist_ok=True)
    pf = d / "PROTOCOL.json"
    h = protocol_hash()
    if pf.exists():
        assert json.loads(pf.read_text())["sha256"] == h, "protocol changed after freezing"
    else:
        pf.write_text(json.dumps({"sha256": h, "protocol": PROTOCOL}, indent=1, sort_keys=True))
    jobs = []
    for r in PROTOCOL["regimes"]:
        for s in PROTOCOL["seeds"]:
            jobs.append((str(root), r, "M0", 0.0, s))
            for lam in PROTOCOL["lambdas"]:
                jobs.append((str(root), r, "M4", lam, s))
    print("jobs", len(jobs), flush=True)
    with Pool(workers) as pool:
        recs = []
        for i, rec in enumerate(pool.imap_unordered(one_job, jobs), 1):
            recs.append(rec)
            print(i, rec["regime"], rec["variant"], rec["lambda"], rec["seed"], "val", round(rec["validation_mse"], 9),
                  "k", rec["fitted_k"], flush=True)
    (d / "all_runs.json").write_text(json.dumps(sorted(recs, key=lambda r: (r["regime"], r["variant"], r["lambda"], r["seed"])), indent=1))
    return recs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.root, a.workers)
