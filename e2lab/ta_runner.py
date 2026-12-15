"""Shared training and evaluation job for the follow-up studies. Same metrics as ta_validation_sweep."""
import json
from pathlib import Path

SPLITS = ["test", "ood_energy", "ood_size", "ood_topology"]


def train_eval(base, regime, variant, lam, seed, iterations, hidden):
    import numpy as np, torch
    from .train import fit, read_split
    from .models import rollout
    model, info = fit(base, regime, variant, seed=seed, iterations=iterations, hidden=hidden, lambda_pen=lam, out=None)
    model.eval()
    rec = {"regime": regime, "variant": variant, "lambda": lam, "seed": seed, "best_iter": info["best_iter"],
           "validation_mse": info["best_val_mse"], "fitted_k": info["fitted_k"], "elapsed_sec": info["elapsed_sec"], "splits": {}}
    for split in SPLITS:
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
    return rec


def cached(path, fn):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    rec = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))
    return rec
