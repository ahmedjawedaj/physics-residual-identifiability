"""Long training of M2, M4 and M5 from other starting stiffness values (exploratory).

Questions: after 15,000 iterations, does the fitted stiffness still follow its starting value? Does validation loss pick a
model with the right stiffness? Does the residual slope at rest, a(0,0), show a wrong stiffness?

Same settings as e2lab.long_training, regimes R1 and R2, ten data draws, seeds 11, 22 and 33. The start 0.7 comes from
runs/long_training/start_0.7. A stiffness is called wrong if it is off by more than 0.1, and a slope is flagged above 0.1.
These are the limits already used in app/backend/monitor.py.

Status: run on 25 December 2026, after the report was submitted. Exploratory, no frozen protocol.

  python -m e2lab.long_training_starts --train      trains the starts 0.3, 1.0 and 1.5, then analyses
  python -m e2lab.long_training_starts              analyses the saved runs
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch

from . import long_training as lt
from .models import rollout

STARTS, REGIMES, MARKS, SEEDS, LIMIT = (0.3, 1.0, 1.5), ("R1", "R2"), [180, 3600, 15000], [11, 22, 33], 0.1


def train(root, out):
    regimes, true_k = lt.REGIMES, lt.TRUE_K
    for s in STARTS:
        lt.REGIMES, lt.TRUE_K = REGIMES, {r: s for r in REGIMES}  # run() starts at TRUE_K when start is "true"
        res, w = lt.run(root, MARKS, SEEDS, "true")
        (out / f"start_{s}.json").write_text(json.dumps(res))
        np.savez_compressed(out / f"start_{s}_final_weights.npz", weights=w[:, -1], order=np.array(lt.ORDER))
    lt.REGIMES, lt.TRUE_K = regimes, true_k


def read_models(weights, regimes, data):
    """Fitted k, residual slope a(0,0) and validation score of every saved model."""
    (_, val, scale), index, _, edges, dt = data
    jobs, rows = [(r, m, d, s) for s in SEEDS for d in lt.DRAWS for r in regimes for m in lt.MODELS], []
    for w, (r, m, d, s) in zip(weights, jobs):
        model, o = lt.build(m, .7, 16), 0
        p = dict(model.named_parameters())
        with torch.no_grad():
            for q in lt.ORDER:
                n = p[q].numel()
                p[q].copy_(torch.from_numpy(w[o:o + n].copy()).view(p[q].shape))
                o += n
            v = torch.from_numpy(val[index[r, d]]).reshape(32, 51, 2, 6)
            sc = torch.from_numpy(scale[index[r, d]]).view(1, 1, 2, 1)
            score = float((((rollout(model, v[:, 0], edges, dt, 50) - v) / sc)[:, [5, 25, 50]] ** 2).mean())
        z = torch.zeros(1, 1, requires_grad=True)
        slope = 0. if m == "M5" else torch.autograd.grad(model.residual(z, torch.zeros(1, 1)).sum(), z)[0].item()
        rows.append(dict(regime=r, model=m, draw=d, seed=s, fitted_k=model.k.item(), slope=slope, val=score, wrong=abs(model.k.item() - lt.TRUE_K[r]) > LIMIT))
    return rows


def analyse(root, out):
    data, base = lt.load(root), out.parent / "start_0.7"
    runs = {0.7: json.loads((base / "results.json").read_text()), **{s: json.loads((out / f"start_{s}.json").read_text()) for s in STARTS}}
    x, cells = sorted(runs), []
    for it in MARKS:
        for r in REGIMES:
            for m in lt.MODELS:
                g = lambda q: np.array([[y[q] for y in runs[s] if (y["regime"], y["model"], y["iterations"]) == (r, m, it)] for s in x])
                k = g("fitted_k")
                cells.append(dict(iterations=it, regime=r, model=m, starts=x, mean_fitted_k=k.mean(1).tolist(), mean_position_rmse_50=g("position_rmse_50").mean(1).tolist(),
                                  slope_of_fitted_k_on_start=float(np.polyfit(x, k, 1)[0].mean())))
    first = read_models(np.load(base / "final_weights.npz")["weights"], lt.REGIMES, data)
    groups = {}
    for y in first:
        groups.setdefault((y["regime"], y["draw"], y["seed"]), []).append(y)
    picks = [min(v, key=lambda y: y["val"]) for v in groups.values()]
    every = first + [y for s in STARTS for y in read_models(np.load(out / f"start_{s}_final_weights.npz")["weights"], REGIMES, data)]
    hybrids = [y for y in every if y["model"] != "M5"]
    flag = lambda y: abs(y["slope"]) > LIMIT
    return {"status": "exploratory, run after report submission", "cells": cells,
            "pick_by_validation_start_0.7": {"choices": len(picks), "wrong_stiffness": sum(y["wrong"] for y in picks)},
            "read_slope_M2_M4_all_starts": {"models": len(hybrids), "wrong": sum(y["wrong"] for y in hybrids), "wrong_and_flagged": sum(y["wrong"] and flag(y) for y in hybrids),
                                            "correct_but_flagged": sum(flag(y) and not y["wrong"] for y in hybrids)}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--out", default="runs/long_training/more_starts")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.train:
        train(a.root, out)
    s = analyse(a.root, out)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "cells"}, indent=1))
