"""Long training of M2, M4 and M5 on the ten Phase 21 data draws (exploratory).

Question: is the forecast penalty of the gauge-fixed model M5 at 180 iterations a limit of the model or of the budget?

Settings follow the Phase 22 base arm: Adam with rate 0.012, gradient clip 2, batches of 32 windows of 5 steps, errors divided
by the training standard deviation, M4 penalty 0.01, best checkpoint by the same validation score. Only the number of
iterations changes. --start true begins at the true tangent stiffness (1.0, and 1.3 in R3) instead of 0.7.

Status: run on 25 December 2026, after the report was submitted. Exploratory, no frozen protocol, p values are not corrected.

The training loop is in long_training.c and is compiled on first use (gcc with OpenMP). The test split is scored with the
PyTorch models. The check step compares the 180 and 720 iteration results with the stored Phase 22 evaluations.

  python -m e2lab.long_training --marks 180,720,1800,3600,10000,15000 --out runs/long_training/start_0.7
  python -m e2lab.long_training --marks 180,3600 --start true --out runs/long_training/start_true
"""
import argparse, ctypes, itertools, json, math, platform, subprocess, tempfile, time
from pathlib import Path

import numpy as np
import torch

from .models import rollout
from .phase22_gauge import build, draw_root
from .train import read_split

REGIMES = ("R0", "R1", "R2", "R3")
MODELS = ("M2", "M4", "M5")
DRAWS = range(301000, 301010)
TRUE_K = {"R0": 1.0, "R1": 1.0, "R2": 1.0, "R3": 1.3}
PENALTY_M4 = 0.01
ORDER = ["log_k"] + [f"residual.net.{i}.{q}" for i in (0, 2, 4) for q in ("weight", "bias")]


def compile_loop():
    out = Path(tempfile.mkdtemp()) / "long_training.so"
    src = Path(__file__).with_name("long_training.c")
    wide = ["-mprefer-vector-width=512"] if platform.machine() == "x86_64" else []
    subprocess.run(["gcc", "-O3", "-march=native", *wide, "-ffast-math", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(out), "-lm"], check=True)
    return ctypes.CDLL(str(out))


def load(root):
    data, index, test = [], {}, {}
    for r, d in itertools.product(REGIMES, DRAWS):
        train, edges, dt = read_split(draw_root(root, d), r, "train")
        val = read_split(draw_root(root, d), r, "val")[0]
        test[r, d] = read_split(draw_root(root, d), r, "test")[0]
        windows = np.stack([val[:8, s:s + 51].numpy() for s in (0, 40, 80, 120)])
        index[r, d] = len(data)
        data.append((train.numpy(), windows, train.std(dim=(0, 1, 3), unbiased=False).clamp(min=.05).numpy()))
    return [np.ascontiguousarray(np.stack(x), np.float32) for x in zip(*data)], index, test, edges, dt


def run(root, marks, seeds, start):
    (train, val, scale), index, test, edges, dt = load(root)
    jobs = [(r, m, d, s) for s in seeds for d in DRAWS for r in REGIMES for m in MODELS]
    k0 = {r: TRUE_K[r] if start == "true" else 0.7 for r in REGIMES}
    n = marks[-1]
    rows, cols = np.empty((2, len(seeds), n, 32), np.int32)
    for a, s in enumerate(seeds):
        rng = np.random.default_rng(s)
        for t in range(n):
            rows[a, t] = rng.integers(0, train.shape[1], size=32, dtype=np.int64)
            cols[a, t] = rng.integers(0, train.shape[2] - 5, size=32, dtype=np.int64)
    first = np.empty((len(jobs), 355), np.float32)
    for x, (r, m, d, s) in enumerate(jobs):
        torch.manual_seed(s)
        p = dict(build(m, k0[r], 16).named_parameters())
        first[x] = np.concatenate([p[q].detach().numpy().ravel() for q in ORDER])
    ints = lambda v: np.array(v, np.int32)
    arrays = [train, val, scale, ints([index[r, d] for r, _, d, _ in jobs]), ints([seeds.index(s) for *_, s in jobs]),
              np.array([m == "M5" for _, m, _, _ in jobs], np.float32), np.array([PENALTY_M4 * (m == "M4") for _, m, _, _ in jobs], np.float32),
              rows, cols, first]
    weights = np.empty((len(jobs), len(marks), 355), np.float32)
    best = np.empty((len(jobs), len(marks)), np.int32)
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    t0 = time.time()
    compile_loop().train(len(jobs), n, *map(ptr, arrays), len(marks), ptr(ints(marks)), ptr(weights), ptr(best))
    print(f"trained {len(jobs)} models for {n} iterations in {time.time() - t0:.0f} s", flush=True)
    results = []
    with torch.no_grad():
        for x, (r, m, d, s) in enumerate(jobs):
            for y, it in enumerate(marks):
                model, o = build(m, k0[r], 16), 0
                p = dict(model.named_parameters())
                for q in ORDER:
                    p[q].copy_(torch.from_numpy(weights[x, y, o:o + p[q].numel()].copy()).view(p[q].shape))
                    o += p[q].numel()
                pred = rollout(model, test[r, d][:, 0], edges, dt, 200)
                rmse = lambda h: float((pred[:, h, 0] - test[r, d][:, h, 0]).square().mean().sqrt())
                results.append(dict(regime=r, model=m, draw=d, seed=s, iterations=it, fitted_k=float(model.k),
                                    position_rmse_50=rmse(50), position_rmse_200=rmse(200), best_step=int(best[x, y])))
    return results, weights


def sign_flip(diffs):
    obs = abs(sum(diffs))
    return float(np.mean([abs(sum(a * b for a, b in zip(diffs, s))) >= obs - 1e-12 for s in itertools.product((1, -1), repeat=len(diffs))]))


def summarise(results):
    get = {(x["regime"], x["model"], x["iterations"], x["draw"], x["seed"]): x for x in results}
    seeds = sorted({x["seed"] for x in results})
    out = []
    for r, it in itertools.product(REGIMES, sorted({x["iterations"] for x in results})):
        cell = {m: [[get[r, m, it, d, s] for s in seeds] for d in DRAWS] for m in MODELS}
        flat = {m: [x for row in cell[m] for x in row] for m in MODELS}
        rec = {"regime": r, "iterations": it, "true_tangent_stiffness": TRUE_K[r],
               "mean_fitted_k": {m: float(np.mean([x["fitted_k"] for x in flat[m]])) for m in MODELS},
               "mean_position_rmse_50": {m: float(np.mean([x["position_rmse_50"] for x in flat[m]])) for m in MODELS}, "pairs": {}}
        for a, b in (("M5", "M2"), ("M5", "M4"), ("M4", "M2")):
            q = [float(np.mean([math.log(x["position_rmse_50"] / y["position_rmse_50"]) for x, y in zip(u, v)])) for u, v in zip(cell[a], cell[b])]
            rec["pairs"][f"{a} over {b}"] = {"geometric_mean_error_ratio": math.exp(float(np.mean(q))), "draws_with_lower_error": sum(z < 0 for z in q),
                                             "of_draws": len(q), "p_sign_flip_uncorrected": sign_flip(q)}
        out.append(rec)
    return out


def check(root, results):
    """Largest differences from the stored Phase 22 jobs with the same settings."""
    get = {(x["regime"], x["model"], x["draw"], x["seed"], x["iterations"]): x for x in results}
    n = dk = de = 0
    for f in (Path(root) / "runs/phase22/models").glob("*/*/eval.json"):
        d = json.loads(f.read_text())
        s, h = d["spec"], d["spec"]["hp"]
        key = (s["regime"], s["method"], s["draw"], s["seed"], h["iterations"])
        same = h.get("k_lr_mult", 1) == 1 and s["k_init"] == .7 and s["n_train"] == 200 and not s.get("noise") and h["lr"] == .012 and h["penalty"] in (0, PENALTY_M4)
        if same and key in get:
            n += 1
            dk = max(dk, abs(get[key]["fitted_k"] - d["fitted_k"]))
            de = max(de, abs(get[key]["position_rmse_50"] / d["sets"]["test"]["pos_rmse"]["50"] - 1))
    return {"stored_jobs_compared": n, "max_abs_difference_fitted_k": dk, "max_relative_difference_position_rmse_50": de}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--marks", default="180,720,1800,3600,10000,15000")
    ap.add_argument("--seeds", default="11,22,33")
    ap.add_argument("--start", choices=("0.7", "true"), default="0.7")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, w = run(a.root, [int(x) for x in a.marks.split(",")], [int(x) for x in a.seeds.split(",")], a.start)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"status": "exploratory, run after report submission, p values uncorrected", "start_k": a.start, "m4_penalty": PENALTY_M4, "cells": summarise(res)}
    if a.start == "0.7":
        summary["check_against_phase22"] = check(a.root, res)
        print(summary["check_against_phase22"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "results.json").write_text(json.dumps(res, indent=0))
    np.savez_compressed(out / "final_weights.npz", weights=w[:, -1], order=np.array(ORDER))
