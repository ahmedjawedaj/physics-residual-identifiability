"""Prospective shared correct-form physics control on new graph draws.

Physical parameters are fitted only on training states and ridge regularization
is selected using validation rollouts. Held-out sets are read only afterward.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

from .extended_graph_pilot import PROTOCOL as BASE, digest, frozen, generate
from .models import GraphDynamics, rollout
from .physics import field
from .train import fit

PROTOCOL = {"id": "SHARED_PHYSICS18_V1", "draws": list(range(281400, 281410)),
            "optimizer_seeds": [11, 23], "updates": 120, "origin": 20,
            "forecast": 50, "ridge_grid": [0.0, 1e-5, 1e-3, 1e-1],
            "models": ["M2", "shared_correct_form"],
            "primary": "ordinary_test_draw_mean_step50_position_RMSE_shared_physics_minus_M2",
            "source": "locally_generated_synthetic_scalar_graph",
            "structural_prior": "shared correct-form k,c,beta known; coefficients fitted from training observations only"}
SPLITS = ("test", "ood_parameters", "ood_size", "ood_topology")


def load(folder: Path, split: str):
    with np.load(folder / "data" / f"R2_{split}.npz", allow_pickle=False) as z:
        return z["states"], z["edges"].copy(), float(z["dt"])


def design(states: np.ndarray, edges: np.ndarray, dt: float):
    i, j = edges.T
    q = states[:, 1:-1, 0]
    v = states[:, 1:-1, 1]
    d, w = q[..., j] - q[..., i], v[..., j] - v[..., i]
    cols = []
    for value in (d, w, d ** 3):
        acc = np.zeros(q.shape, dtype=np.float64)
        for e, (a, b) in enumerate(edges):
            acc[..., a] += value[..., e]
            acc[..., b] -= value[..., e]
        cols.append(acc.reshape(-1))
    target = ((states[:, 2:, 1] - states[:, :-2, 1]) / (2 * dt)).reshape(-1)
    return np.stack(cols, axis=1), target


def physics_predict(states: np.ndarray, edges: np.ndarray, dt: float,
                    coefficients: list[float]) -> np.ndarray:
    origin, steps = PROTOCOL["origin"], PROTOCOL["forecast"]
    t = np.arange(steps + 1) * dt
    out = []
    for case in states:
        y0 = case[origin].reshape(-1)
        sol = solve_ivp(lambda time, y: field(time, y, edges, *coefficients, 0.0),
                        (t[0], t[-1]), y0, t_eval=t, method="DOP853", rtol=1e-9, atol=1e-11)
        if not sol.success:
            raise RuntimeError(sol.message)
        out.append(sol.y.T.reshape(steps + 1, 2, states.shape[-1]))
    return np.stack(out).astype(np.float32)


def select_physics(folder: Path) -> dict:
    train, edges, dt = load(folder, "train")
    val, ve, vd = load(folder, "val")
    if not np.array_equal(edges, ve) or abs(dt - vd) > 1e-7:
        raise ValueError("train/val mismatch")
    x, y = design(train, edges, dt)
    candidates = []
    for ridge in PROTOCOL["ridge_grid"]:
        k, c, beta = np.linalg.solve(x.T @ x + ridge * np.eye(3), x.T @ y)
        coeff = np.clip([k, c, beta], 0.0, 3.0).tolist()
        pred = physics_predict(val, edges, dt, coeff)
        truth = val[:, PROTOCOL["origin"]:PROTOCOL["origin"] + PROTOCOL["forecast"] + 1]
        score = float(np.mean((pred[:, -1, 0] - truth[:, -1, 0]) ** 2))
        candidates.append({"ridge": ridge, "coefficients": coeff, "val_position_mse_50": score})
    chosen = min(candidates, key=lambda row: row["val_position_mse_50"])
    return {"chosen": chosen, "candidates": candidates, "train_sha256": digest(folder / "data" / "R2_train.npz"),
            "val_sha256": digest(folder / "data" / "R2_val.npz")}


def exact_p(values: np.ndarray) -> float:
    target = abs(values.mean())
    return float(np.mean([abs(np.mean(values * np.asarray(s))) >= target - 1e-12
                          for s in itertools.product((-1, 1), repeat=len(values))]))


def run(root: Path) -> dict:
    root = Path(root)
    frozen(root / "FROZEN_PROTOCOL.json", PROTOCOL)
    training = []
    for draw in PROTOCOL["draws"]:
        folder = root / "draws" / str(draw)
        generate(folder, {**BASE, "id": "SHARED_PHYSICS18_DRAW", "seed": draw})
        physical = select_physics(folder)
        frozen(folder / "SHARED_PHYSICS_TRAINING.json", physical)
        for seed in PROTOCOL["optimizer_seeds"]:
            ck = folder / "results" / "R2" / "M2" / f"seed_{seed}" / "model.pt"
            if not ck.exists():
                _, info = fit(folder, "R2", "M2", seed=seed, iterations=120, out=folder / "results")
            else:
                info = json.loads((ck.parent / "train_summary.json").read_text())
            training.append({"draw": draw, "seed": seed, "checkpoint_sha256": digest(ck),
                             "best_val_mse": info["best_val_mse"], "train_sha256": physical["train_sha256"],
                             "val_sha256": physical["val_sha256"]})
        print(f"trained and selected draw {draw}", flush=True)
    frozen(root / "TRAINING_AUDIT.json", training)
    rows = []
    torch.set_num_threads(1)
    for draw in PROTOCOL["draws"]:
        folder = root / "draws" / str(draw)
        manifest = json.loads((folder / "data" / "manifest.json").read_text())
        physical = json.loads((folder / "SHARED_PHYSICS_TRAINING.json").read_text())
        for split in SPLITS:
            path = folder / "data" / f"R2_{split}.npz"
            if digest(path) != manifest["splits"][split]["file_sha256"]:
                raise ValueError("heldout data hash mismatch")
            states, edges, dt = load(folder, split)
            origin, steps = PROTOCOL["origin"], PROTOCOL["forecast"]
            truth = states[:, origin:origin + steps + 1]
            preds = {"shared_correct_form": physics_predict(states, edges, dt,
                     physical["chosen"]["coefficients"])}
            for seed in PROTOCOL["optimizer_seeds"]:
                audit = next(x for x in training if x["draw"] == draw and x["seed"] == seed)
                ck = folder / "results" / "R2" / "M2" / f"seed_{seed}" / "model.pt"
                if digest(ck) != audit["checkpoint_sha256"]:
                    raise ValueError("checkpoint hash mismatch")
                payload = torch.load(ck, weights_only=True, map_location="cpu")
                model = GraphDynamics("M2", hidden=payload["hidden"]).eval()
                model.load_state_dict(payload["weights"])
                with torch.no_grad():
                    preds[f"M2_s{seed}"] = rollout(model, torch.from_numpy(states[:, origin]),
                                                     torch.from_numpy(edges), dt, steps).numpy()
            for method, pred in preds.items():
                error = pred[:, -1, 0] - truth[:, -1, 0]
                rows.append({"draw": draw, "split": split, "method": method,
                             "position_rmse_50": float(np.sqrt(np.mean(error ** 2))),
                             "per_trajectory_rmse_50": np.sqrt(np.mean(error ** 2, axis=1)).tolist()})
                out = root / "predictions" / str(draw) / split / f"{method}.npz"
                out.parent.mkdir(parents=True, exist_ok=True)
                if out.exists():
                    with np.load(out, allow_pickle=False) as z:
                        if not np.array_equal(z["prediction"], pred) or not np.array_equal(z["reference"], truth):
                            raise ValueError("frozen predictions changed")
                else:
                    np.savez_compressed(out, prediction=pred, reference=truth, edges=edges, dt=np.float32(dt))
        print(f"evaluated draw {draw}", flush=True)
    frozen(root / "ALL_RESULTS.json", rows)
    analysis = {}
    for split in SPLITS:
        neural = np.asarray([np.mean([r["position_rmse_50"] for r in rows if r["draw"] == draw
                                    and r["split"] == split and r["method"] in ("M2_s11", "M2_s23")])
                             for draw in PROTOCOL["draws"]])
        physics = np.asarray([next(r["position_rmse_50"] for r in rows if r["draw"] == draw
                                   and r["split"] == split and r["method"] == "shared_correct_form")
                              for draw in PROTOCOL["draws"]])
        difference = physics - neural
        analysis[split] = {"M2_mean": float(neural.mean()), "shared_correct_form_mean": float(physics.mean()),
                           "physics_minus_M2_per_draw": difference.tolist(),
                           "physics_wins": int(np.sum(difference < 0)),
                           "exact_two_sided_signflip_p": exact_p(difference)}
    report = {"protocol": PROTOCOL["id"], "checkpoints": len(training), "evaluation_records": len(rows),
              "by_split": analysis, "limitations": "Same forecast state and origin. Correct-form baseline knows force structure; different parameter budget. Synthetic full-state observations."}
    frozen(root / "ANALYSIS.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.out)["by_split"], indent=2))
