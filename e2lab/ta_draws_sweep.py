"""Data-draw replication of the validation-selected penalty study. Protocol TA_DRAWS_V1, hashed locally before training.

Every earlier sweep used one dataset per regime and varied only the optimizer seed. Here five new datasets are generated
(dataset seeds 701 to 705, different from the original 651) for R1 and R2 with the same generator, and the study is repeated.
Conditions: default (width 16, 160 updates, 200 trajectories, optimizer seeds 41 to 43) and full (width 64, 720 updates,
1000 trajectories, optimizer seed 41). Analysis plan fixed before training: per regime and condition, count validation-selected
models with stiffness error above 0.1, report the count per draw, and give a Clopper-Pearson 95% interval for the proportion
(optimistic, because models within a draw share data). Exploratory, no outside timestamp.

Usage: python -m e2lab.ta_draws_sweep --root . [--workers 4] [--max-jobs N] [--cond default|full]
"""
import argparse, hashlib, json
from multiprocessing import Pool
from pathlib import Path
from .ta_runner import train_eval, cached

PROTOCOL = {
    "id": "TA_DRAWS_V1",
    "status": "exploratory, frozen locally before training, no outside timestamp",
    "regimes": ["R1", "R2"],
    "dataset_seeds": [701, 702, 703, 704, 705],
    "original_dataset_seed": 651,
    "conditions": {"default": {"hidden": 16, "iterations": 160, "n_train": 200, "optimizer_seeds": [41, 42, 43]},
                   "full": {"hidden": 64, "iterations": 720, "n_train": 1000, "optimizer_seeds": [41]}},
    "lambdas": [0.0, 0.001, 0.01, 0.1, 1.0],
    "selection_rule": "per (draw, condition, regime, optimizer seed) the penalty with the lowest best_val_mse. Test splits are read only after training.",
    "analysis_plan": "count validation-selected models with stiffness error above 0.1 per regime and condition, per draw, with Clopper-Pearson 95% interval (optimistic, models share data within a draw)",
    "physics_wrong_threshold": 0.10,
    "tangent_stiffness": {"R1": 1.0, "R2": 1.0},
}


def protocol_hash():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()


def build_draw(root, dseed):
    """results/ta_draws_sweep/draws/d<seed>/{default,full}/data. Same generator and stream recipe as e2lab.dataset."""
    import numpy as np
    from .dataset import trajectories
    from .physics import graph, initial_state, simulate
    base = Path(root) / "results" / "ta_draws_sweep" / "draws" / f"d{dseed}"
    for cond, n_train in (("default", 200), ("full", 1000)):
        data = base / cond / "data"
        data.mkdir(parents=True, exist_ok=True)
        for r in PROTOCOL["regimes"]:
            for split in ["train", "val", "test", "ood_energy", "ood_size", "ood_topology"]:
                dst = data / f"{r}_{split}.npz"
                if dst.exists():
                    continue
                topology = "ring" if split == "ood_topology" else "chain"
                n = 8 if split in ("ood_size", "ood_topology") else 6
                if split == "train" and cond == "full":
                    src = base / "default" / "data" / f"{r}_train.npz"
                    rng = np.random.default_rng(np.random.SeedSequence([dseed, ord(r[-1]), 11]))
                    edges = graph("chain", 6)
                    states = []
                    for _ in range(n_train):
                        y0 = initial_state(rng, n=6, amplitude=.55, vel_amplitude=.2)
                        states.append(simulate(y0, edges, regime=r, steps=201)[1])
                    states = np.asarray(states, dtype=np.float32)
                    with np.load(src) as f:
                        states[:200] = f["states"]
                        np.savez_compressed(dst, states=states, edges=f["edges"], ids=np.array([f"{r}-train-{j:04}" for j in range(n_train)]), dt=f["dt"])
                    continue
                s, e, ids = trajectories(r, split, n, dseed, ood=split == "ood_energy", topology=topology, steps=201)
                np.savez_compressed(dst, states=s, edges=e, ids=ids, dt=np.float32(10 / 200))
    return base


def job(a):
    root, dseed, cond, regime, variant, lam, oseed = a
    cfg = PROTOCOL["conditions"][cond]
    base = Path(root) / "results" / "ta_draws_sweep" / "draws" / f"d{dseed}" / cond
    f = Path(root) / "results" / "ta_draws_sweep" / "runs" / f"d{dseed}_{cond}_{regime}_{variant}_lam{lam}_seed{oseed}.json"
    return cached(f, lambda: {"draw": dseed, "condition": cond, **train_eval(str(base), regime, variant, lam, oseed, cfg["iterations"], cfg["hidden"])})


def run(root, workers, max_jobs=None, cond_filter=None):
    root = Path(root)
    d = root / "results" / "ta_draws_sweep"
    d.mkdir(parents=True, exist_ok=True)
    h = protocol_hash()
    pf = d / "PROTOCOL.json"
    if pf.exists():
        assert json.loads(pf.read_text())["sha256"] == h, "protocol changed after freezing"
    else:
        pf.write_text(json.dumps({"sha256": h, "protocol": PROTOCOL}, indent=1, sort_keys=True))
    for ds in PROTOCOL["dataset_seeds"]:
        build_draw(root, ds)
    jobs = []
    for cond, cfg in PROTOCOL["conditions"].items():
        if cond_filter and cond != cond_filter:
            continue
        for ds in PROTOCOL["dataset_seeds"]:
            for r in PROTOCOL["regimes"]:
                for s in cfg["optimizer_seeds"]:
                    jobs.append((str(root), ds, cond, r, "M0", 0.0, s))
                    for lam in PROTOCOL["lambdas"]:
                        jobs.append((str(root), ds, cond, r, "M4", lam, s))
    have = {p.name for p in (d / "runs").glob("*.json")} if (d / "runs").exists() else set()
    todo = [j for j in jobs if f"d{j[1]}_{j[2]}_{j[3]}_{j[4]}_lam{j[5]}_seed{j[6]}.json" not in have]
    print("jobs", len(jobs), "todo", len(todo), flush=True)
    if max_jobs:
        todo = todo[:max_jobs]
    with Pool(workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(job, todo), 1):
            print(i, rec["draw"], rec["condition"], rec["regime"], rec["variant"], rec["lambda"], rec["seed"], "k", round(rec["fitted_k"], 3), flush=True)
    recs = [json.loads(p.read_text()) for p in sorted((d / "runs").glob("*.json"))]
    (d / "all_runs.json").write_text(json.dumps(recs, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-jobs", type=int, default=None)
    p.add_argument("--cond", default=None)
    a = p.parse_args()
    run(a.root, a.workers, a.max_jobs, a.cond)
