"""Scale check for the validation sweep: wider network, more updates, five times more training data.

Protocol TA_SCALED_V1 is written and hashed locally before any model is trained. It has no outside
timestamp, so it is a frozen protocol and not a pre-registration. The study is exploratory and covers R1 and R2 only.

The training set is 1000 trajectories per regime. It is built from the same generator and the same random stream as
the original 200, so the first 200 are identical and 800 are new. Validation, test and the three OOD splits are the
original files, unchanged. Selection rule and metrics are the same as TA_VALSWEEP_V1.

Usage: python -m e2lab.ta_scaled_sweep --root . [--workers 4] [--max-jobs N]
"""
import argparse, hashlib, json, shutil
from multiprocessing import Pool
from pathlib import Path

PROTOCOL = {
    "id": "TA_SCALED_V1",
    "status": "exploratory scale check, frozen locally before training, no outside timestamp",
    "regimes": ["R1", "R2"],
    "seeds": [41, 42, 43, 44, 45],
    "lambdas": [0.0, 0.001, 0.01, 0.1, 1.0],
    "baseline": "M0 physics only, same seeds and same training set",
    "iterations": 720,
    "hidden": 64,
    "n_train": 1000,
    "training": "e2lab.train.fit with hidden 64, 720 updates, horizon 5, batch 40, lr 0.012",
    "selection_rule": "per (regime, seed) the penalty with the lowest best_val_mse. Test splits are read only after training.",
    "splits": ["test", "ood_energy", "ood_size", "ood_topology"],
    "tangent_stiffness": {"R1": 1.0, "R2": 1.0},
    "physics_wrong_threshold": 0.10,
    "forecast_metric": "position RMSE at step 50 (q_rmse_50), also 10 and 200",
}


def protocol_hash():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()


def build_root(root):
    """Make results/ta_scaled_sweep/root/data with a 1000-trajectory train file and the original other splits."""
    import numpy as np
    from .dataset import SPLITS
    from .physics import graph, initial_state, simulate
    base = Path(root) / "results" / "ta_scaled_sweep" / "root"
    data = base / "data"
    data.mkdir(parents=True, exist_ok=True)
    for r in PROTOCOL["regimes"]:
        for s in ["val", "test", "ood_energy", "ood_size", "ood_topology"]:
            dst = data / f"{r}_{s}.npz"
            if not dst.exists():
                shutil.copyfile(Path(root) / "data" / f"{r}_{s}.npz", dst)
        dst = data / f"{r}_train.npz"
        if dst.exists():
            continue
        with np.load(Path(root) / "data" / f"{r}_train.npz") as f:
            orig, edges0, dt = f["states"], f["edges"], f["dt"]
        rng = np.random.default_rng(np.random.SeedSequence([651, ord(r[-1]), 11]))
        edges = graph("chain", 6)
        states = []
        for j in range(PROTOCOL["n_train"]):
            y0 = initial_state(rng, n=6, amplitude=.55, vel_amplitude=.2)
            _, x = simulate(y0, edges, regime=r, steps=201)
            states.append(x)
        states = np.asarray(states, dtype=np.float32)
        assert np.allclose(states[:200], orig, atol=1e-9), "first 200 must match the original training set"
        states[:200] = orig  # keep the original 200 bit for bit
        ids = np.array([f"{r}-train-{j:04}" for j in range(len(states))])
        np.savez_compressed(dst, states=states, edges=edges0, ids=ids, dt=dt)
    return str(base)


def one_job(args):
    root, base, regime, variant, lam, seed = args
    import numpy as np, torch
    from .train import fit, read_split
    from .models import rollout
    out = Path(root) / "results" / "ta_scaled_sweep" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{regime}_{variant}_lam{lam}_seed{seed}.json"
    if f.exists():
        return json.loads(f.read_text())
    model, info = fit(base, regime, variant, seed=seed, iterations=PROTOCOL["iterations"], hidden=PROTOCOL["hidden"],
                      lambda_pen=lam, out=None)
    model.eval()
    rec = {"regime": regime, "variant": variant, "lambda": lam, "seed": seed, "best_iter": info["best_iter"],
           "validation_mse": info["best_val_mse"], "fitted_k": info["fitted_k"],
           "elapsed_sec": info["elapsed_sec"], "splits": {}}
    for split in PROTOCOL["splits"]:
        states, edges, dt = read_split(base, regime, split)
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


def run(root, workers, max_jobs=None):
    root = Path(root)
    d = root / "results" / "ta_scaled_sweep"
    d.mkdir(parents=True, exist_ok=True)
    pf = d / "PROTOCOL.json"
    h = protocol_hash()
    if pf.exists():
        assert json.loads(pf.read_text())["sha256"] == h, "protocol changed after freezing"
    else:
        pf.write_text(json.dumps({"sha256": h, "protocol": PROTOCOL}, indent=1, sort_keys=True))
    base = build_root(root)
    jobs = []
    for r in PROTOCOL["regimes"]:
        for s in PROTOCOL["seeds"]:
            jobs.append((str(root), base, r, "M0", 0.0, s))
            for lam in PROTOCOL["lambdas"]:
                jobs.append((str(root), base, r, "M4", lam, s))
    done = {p.name for p in (d / "runs").glob("*.json")} if (d / "runs").exists() else set()
    todo = [j for j in jobs if f"{j[2]}_{j[3]}_lam{j[4]}_seed{j[5]}.json" not in done]
    print("jobs", len(jobs), "todo", len(todo), flush=True)
    if max_jobs:
        todo = todo[:max_jobs]
    with Pool(workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(one_job, todo), 1):
            print(i, rec["regime"], rec["variant"], rec["lambda"], rec["seed"], "val", round(rec["validation_mse"], 9),
                  "k", round(rec["fitted_k"], 4), "sec", rec["elapsed_sec"], flush=True)
    recs = [json.loads(p.read_text()) for p in sorted((d / "runs").glob("*.json"))]
    (d / "all_runs.json").write_text(json.dumps(sorted(recs, key=lambda r: (r["regime"], r["variant"], r["lambda"], r["seed"])), indent=1))
    return recs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-jobs", type=int, default=None)
    a = p.parse_args()
    run(a.root, a.workers, a.max_jobs)
