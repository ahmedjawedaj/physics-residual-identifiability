"""Factor ablation for the R2 change seen in TA_SCALED_V1. Protocol TA_ABLATE_V1, hashed locally before training.

TA_SCALED_V1 changed three things at once: width 16 to 64, updates 160 to 720, training trajectories 200 to 1000.
Here each factor is changed alone, in R1 (control) and R2, with the same five optimizer seeds and the same penalties.
Stage A: the three single-factor conditions. Stage B (pairs) runs only if the rule below says so.
Rule fixed before any training: pairs run only if, in stage A, no single factor gives R2 a validation-selected
stiffness-wrong count of 1 or fewer out of 5. Exploratory, one dataset per regime, no outside timestamp.

Usage: python -m e2lab.ta_ablation_sweep --root . --stage A [--workers 4] [--max-jobs N]
"""
import argparse, hashlib, json
from multiprocessing import Pool
from pathlib import Path
from .ta_runner import train_eval, cached

BASE = {"hidden": 16, "iterations": 160, "n_train": 200}
FULL = {"hidden": 64, "iterations": 720, "n_train": 1000}
CONDITIONS = {
    "A": {"width": {"hidden": 64}, "updates": {"iterations": 720}, "data": {"n_train": 1000}},
    "B": {"width_updates": {"hidden": 64, "iterations": 720}, "updates_data": {"iterations": 720, "n_train": 1000},
          "width_data": {"hidden": 64, "n_train": 1000}},
}
PROTOCOL = {
    "id": "TA_ABLATE_V1",
    "status": "exploratory, frozen locally before training, no outside timestamp",
    "reference_conditions": "default = TA_VALSWEEP_V1 (width 16, 160 updates, 200 trajectories), full = TA_SCALED_V1 (width 64, 720, 1000)",
    "regimes": ["R1", "R2"],
    "seeds": [41, 42, 43, 44, 45],
    "lambdas": [0.0, 0.001, 0.01, 0.1, 1.0],
    "base": BASE, "full": FULL, "conditions": CONDITIONS,
    "stage_b_rule": "pairs run only if no stage A single factor gives R2 a validation-selected stiffness-wrong count of 1 or fewer of 5",
    "selection_rule": "per (condition, regime, seed) the penalty with the lowest best_val_mse. Test splits are read only after training.",
    "physics_wrong_threshold": 0.10,
    "tangent_stiffness": {"R1": 1.0, "R2": 1.0},
}


def protocol_hash():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()


def base_for(root, n_train):
    return str(Path(root)) if n_train == 200 else str(Path(root) / "results" / "ta_scaled_sweep" / "root")


def job(a):
    root, cond, regime, variant, lam, seed = a
    cfg = {**BASE, **{**CONDITIONS["A"], **CONDITIONS["B"]}[cond]}
    f = Path(root) / "results" / "ta_ablation_sweep" / "runs" / f"{cond}_{regime}_{variant}_lam{lam}_seed{seed}.json"
    return cached(f, lambda: {"condition": cond, "config": cfg, **train_eval(base_for(root, cfg["n_train"]), regime, variant, lam, seed, cfg["iterations"], cfg["hidden"])})


def run(root, stage, workers, max_jobs=None):
    root = Path(root)
    d = root / "results" / "ta_ablation_sweep"
    d.mkdir(parents=True, exist_ok=True)
    h = protocol_hash()
    pf = d / "PROTOCOL.json"
    if pf.exists():
        assert json.loads(pf.read_text())["sha256"] == h, "protocol changed after freezing"
    else:
        pf.write_text(json.dumps({"sha256": h, "protocol": PROTOCOL}, indent=1, sort_keys=True))
    assert (root / "results" / "ta_scaled_sweep" / "root" / "data").exists(), "run ta_scaled_sweep first (it builds the 1000-trajectory data)"
    jobs = []
    for cond in CONDITIONS[stage]:
        for r in PROTOCOL["regimes"]:
            for s in PROTOCOL["seeds"]:
                jobs.append((str(root), cond, r, "M0", 0.0, s))
                for lam in PROTOCOL["lambdas"]:
                    jobs.append((str(root), cond, r, "M4", lam, s))
    have = {p.name for p in (d / "runs").glob("*.json")} if (d / "runs").exists() else set()
    todo = [j for j in jobs if f"{j[1]}_{j[2]}_{j[3]}_lam{j[4]}_seed{j[5]}.json" not in have]
    print("stage", stage, "jobs", len(jobs), "todo", len(todo), flush=True)
    if max_jobs:
        todo = todo[:max_jobs]
    with Pool(workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(job, todo), 1):
            print(i, rec["condition"], rec["regime"], rec["variant"], rec["lambda"], rec["seed"], "k", round(rec["fitted_k"], 3), "sec", rec["elapsed_sec"], flush=True)
    recs = [json.loads(p.read_text()) for p in sorted((d / "runs").glob("*.json"))]
    (d / "all_runs.json").write_text(json.dumps(recs, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--stage", default="A")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-jobs", type=int, default=None)
    a = p.parse_args()
    run(a.root, a.stage, a.workers, a.max_jobs)
