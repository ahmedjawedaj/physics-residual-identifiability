"""Label-free diagnostic study: does the residual's origin slope flag a wrong stiffness without using labels?

Protocol TA_LABELFREE_V1 is written and hashed locally before any model is trained (no outside timestamp, so
this is a frozen protocol and not a pre-registration). Exploratory.

The 100 hybrid models of TA_VALSWEEP_V1 (M4 at 5 penalties, R0 to R3, seeds 41 to 45, default size) are retrained
with the same settings so the weights can be read. The retrained fitted stiffness must match the stored one,
which is a reproducibility check. The diagnostic D uses model quantities only: D = |residual linear slope at
the origin|. The hidden-stiffness index is slope / k_eff. Labels (the tangent stiffness) are used only to score it.

Usage: python -m e2lab.ta_label_free --root . [--max-jobs N]
"""
import argparse
import hashlib
import json
from pathlib import Path

PROTOCOL = {
    "id": "TA_LABELFREE_V1",
    "status": "exploratory, frozen locally before training, no outside timestamp",
    "models": "M4 at lambdas below, same regimes, seeds and settings as TA_VALSWEEP_V1, retrained to read the weights",
    "regimes": ["R0", "R1", "R2", "R3"],
    "seeds": [41, 42, 43, 44, 45],
    "lambdas": [0.0, 0.001, 0.01, 0.1, 1.0],
    "iterations": 160,
    "hidden": 16,
    "reproducibility_check": "retrained fitted_k equals the TA_VALSWEEP_V1 stored fitted_k within 1e-5, else reported",
    "diagnostic": "D = |residual linear slope at the origin| (from effective(model), no labels). Index H = slope / k_eff",
    "tangent_stiffness": {"R0": 1.0, "R1": 1.0, "R2": 1.0, "R3": 1.3},
    "target": "stiffness error = |fitted_k - tangent stiffness|, wrong if above 0.10 (labels used only for scoring)",
    "flag_threshold": "D above 0.10, chosen before training to match the wrong threshold",
    "analysis_plan": [
        "Spearman correlation of D with stiffness error over all 100 models and per regime",
        "confusion counts of flag (D above 0.10) against wrong (error above 0.10), all 100 and the 20 validation-selected",
        "AUC of validation MSE as a predictor of wrong, as a comparison that also uses no labels",
        "maximum of |D - stiffness error| and of |k_eff - tangent stiffness|, to show the identity behind the diagnostic",
    ],
}


def protocol_hash():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()


def jobs():
    return [(r, lam, s) for r in PROTOCOL["regimes"] for s in PROTOCOL["seeds"] for lam in PROTOCOL["lambdas"]]


def one(root, regime, lam, seed, dest):
    f = dest / f"{regime}_M4_lam{lam}_seed{seed}.json"
    if f.exists():
        return json.loads(f.read_text())
    from .train import fit
    from .phase22_gauge import effective
    model, info = fit(str(root), regime, "M4", seed=seed, iterations=PROTOCOL["iterations"], hidden=PROTOCOL["hidden"], lambda_pen=lam, out=None)
    model.eval()
    eff = effective(model)
    stored = json.loads((Path(root) / "results/ta_validation_sweep/runs" / f"{regime}_M4_lam{lam}_seed{seed}.json").read_text())
    rec = {"regime": regime, "lambda": lam, "seed": seed, "fitted_k": info["fitted_k"], "validation_mse": info["best_val_mse"],
           "k_eff": eff["k_eff"], "residual_slope": eff["residual_linear_slope"], "stored_fitted_k": stored["fitted_k"],
           "stored_validation_mse": stored["validation_mse"]}
    f.write_text(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--max-jobs", type=int, default=10 ** 9)
    a = ap.parse_args()
    root = Path(a.root)
    d = root / "results" / "ta_label_free"
    (d / "runs").mkdir(parents=True, exist_ok=True)
    pf = d / "PROTOCOL.json"
    h = protocol_hash()
    if pf.exists():
        assert json.loads(pf.read_text())["sha256"] == h, "protocol changed after freezing"
    else:
        pf.write_text(json.dumps({"protocol": PROTOCOL, "sha256": h}, indent=1))
    done = 0
    for regime, lam, seed in jobs():
        if (d / "runs" / f"{regime}_M4_lam{lam}_seed{seed}.json").exists():
            continue
        if done >= a.max_jobs:
            break
        r = one(root, regime, lam, seed, d / "runs")
        done += 1
        print(regime, lam, seed, "k", round(r["fitted_k"], 4), "slope", round(r["residual_slope"], 4), "match", abs(r["fitted_k"] - r["stored_fitted_k"]) < 1e-5, flush=True)
    n = len(list((d / "runs").glob("*.json")))
    print("runs", n, "of", len(jobs()))
    if n == len(jobs()):
        runs = [json.loads(p.read_text()) for p in sorted((d / "runs").glob("*.json"))]
        (d / "all_runs.json").write_text(json.dumps(runs, indent=1))


if __name__ == "__main__":
    main()
