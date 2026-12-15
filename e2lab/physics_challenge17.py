"""Prospective graph challenge with per-trajectory system identification.

The correct-form baseline has prior knowledge of the generating equation and
uses 20 observed states. It is explicitly advantaged over the trained models.
"""
from __future__ import annotations

import argparse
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

STUDY = {"id": "PHYSICS_CHALLENGE17_V1", "draws": list(range(281300, 281310)),
         "models": ["M0", "M2", "M4"], "optimizer_seeds": [11, 23],
         "updates": 120, "origin": 20, "forecast": 50,
         "physical_baselines": ["identified_k", "identified_k_c_beta", "oracle_k_c_beta"],
         "primary": "ordinary_test_draw_mean_position_rmse_correct_form_vs_M2",
         "scope": "local_synthetic; identified_baseline_has_history_and_form_advantage"}
SPLITS = ("test", "ood_parameters", "ood_size", "ood_topology")


def estimate(history: np.ndarray, edges: np.ndarray, dt: float, full: bool) -> tuple[float, float, float]:
    """Least-squares force identification using only observed prefix states."""
    n = history.shape[-1]
    rows, targets = [], []
    i, j = edges.T
    for t in range(1, len(history) - 1):
        q, v = history[t]
        d, w = q[j] - q[i], v[j] - v[i]
        cols = []
        for edge_values in (d, w, d ** 3):
            a = np.zeros(n, dtype=np.float64)
            np.add.at(a, i, edge_values)
            np.add.at(a, j, -edge_values)
            cols.append(a)
        rows.append(np.stack(cols, axis=1)[:, :3 if full else 1])
        targets.append((history[t + 1, 1] - history[t - 1, 1]) / (2 * dt))
    design = np.concatenate(rows)
    observed_accel = np.concatenate(targets)
    penalty = 1e-6 * np.eye(design.shape[1])
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ observed_accel)
    coefficients = np.clip(coefficients, 0.0, 3.0)
    if full:
        return tuple(float(x) for x in coefficients)
    return float(coefficients[0]), 0.0, 0.0


def physics_rollout(initial: np.ndarray, edges: np.ndarray, dt: float,
                    coefficients: tuple[float, float, float], steps: int) -> np.ndarray:
    t = np.linspace(0.0, steps * dt, steps + 1)
    k, c, beta = coefficients
    sol = solve_ivp(lambda time, state: field(time, state, edges, k, c, beta, 0.0),
                    (t[0], t[-1]), initial.reshape(-1), t_eval=t,
                    method="DOP853", rtol=1e-9, atol=1e-11)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T.reshape(steps + 1, 2, initial.shape[-1])


def paired_p(delta: np.ndarray) -> float:
    observed = abs(float(delta.mean()))
    return float(np.mean([abs(np.mean(delta * np.asarray(signs))) >= observed - 1e-12
                          for signs in itertools.product((-1, 1), repeat=len(delta))]))


def run(root: Path) -> dict:
    root = Path(root)
    frozen(root / "FROZEN_PROTOCOL.json", STUDY)
    training = []
    for draw in STUDY["draws"]:
        folder = root / "draws" / str(draw)
        generate(folder, {**BASE, "id": "PHYSICS_CHALLENGE17_DRAW", "seed": draw})
        for seed in STUDY["optimizer_seeds"]:
            for name in STUDY["models"]:
                path = folder / "results" / "R2" / name / f"seed_{seed}" / "model.pt"
                if not path.exists():
                    _, info = fit(folder, "R2", name, seed=seed, iterations=120, out=folder / "results")
                else:
                    info = json.loads((path.parent / "train_summary.json").read_text())
                training.append({"draw": draw, "seed": seed, "model": name,
                                 "checkpoint_sha256": digest(path), "val_mse": info["best_val_mse"]})
        print(f"trained draw {draw}", flush=True)
    if len(training) != 60:
        raise AssertionError("incomplete matrix")
    frozen(root / "TRAINING_AUDIT.json", training)

    rows = []
    torch.set_num_threads(1)
    for draw in STUDY["draws"]:
        folder = root / "draws" / str(draw)
        oracle = json.loads((folder / "oracle" / "coefficients.json").read_text())
        manifest = json.loads((folder / "data" / "manifest.json").read_text())
        for split in SPLITS:
            data_path = folder / "data" / f"R2_{split}.npz"
            if digest(data_path) != manifest["splits"][split]["file_sha256"]:
                raise ValueError("test data digest mismatch")
            with np.load(data_path, allow_pickle=False) as z:
                states, edges, dt = z["states"], z["edges"].copy(), float(z["dt"])
            origin, horizon = STUDY["origin"], STUDY["forecast"]
            truth = states[:, origin:origin + horizon + 1]
            predictions = {}
            estimates = {name: [] for name in STUDY["physical_baselines"]}
            for name in STUDY["physical_baselines"]:
                arr = []
                for i in range(len(states)):
                    if name == "oracle_k_c_beta":
                        coeff = tuple(oracle[split]["coefficients_k_c_beta"][i])
                    else:
                        coeff = estimate(states[i, :origin + 1], edges, dt,
                                         full=(name == "identified_k_c_beta"))
                    estimates[name].append(list(coeff))
                    arr.append(physics_rollout(states[i, origin], edges, dt, coeff, horizon))
                predictions[name] = np.stack(arr)
            for name in STUDY["models"]:
                preds = []
                for seed in STUDY["optimizer_seeds"]:
                    rec = next(x for x in training if x["draw"] == draw and x["seed"] == seed and x["model"] == name)
                    ckpath = folder / "results" / "R2" / name / f"seed_{seed}" / "model.pt"
                    if digest(ckpath) != rec["checkpoint_sha256"]:
                        raise ValueError("checkpoint digest mismatch")
                    ck = torch.load(ckpath, map_location="cpu", weights_only=True)
                    model = GraphDynamics(name, hidden=ck["hidden"]).eval()
                    model.load_state_dict(ck["weights"])
                    with torch.no_grad():
                        preds.append(rollout(model, torch.from_numpy(states[:, origin]),
                                             torch.from_numpy(edges), dt, horizon).numpy())
                for seed, arr in zip(STUDY["optimizer_seeds"], preds):
                    predictions[f"{name}_s{seed}"] = arr
            for name, arr in predictions.items():
                error = arr[:, -1, 0] - truth[:, -1, 0]
                row = {"draw": draw, "split": split, "method": name,
                       "position_rmse_50": float(np.sqrt(np.mean(error ** 2))),
                       "per_trajectory_position_rmse_50": np.sqrt(np.mean(error ** 2, axis=1)).tolist()}
                rows.append(row)
                out = root / "predictions" / str(draw) / split / f"{name}.npz"
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists():
                    np.savez_compressed(out, prediction=arr.astype(np.float32), reference=truth,
                                        dt=np.float32(dt), edges=edges)
            frozen(root / "predictions" / str(draw) / split / "identified_parameters.json", estimates)
        print(f"evaluated draw {draw}", flush=True)
    frozen(root / "ALL_RESULTS.json", rows)
    out = {}
    for split in SPLITS:
        model = np.asarray([np.mean([r["position_rmse_50"] for r in rows if r["draw"] == draw
                                    and r["split"] == split and r["method"] in ("M2_s11", "M2_s23")])
                            for draw in STUDY["draws"]])
        physical = np.asarray([next(r["position_rmse_50"] for r in rows if r["draw"] == draw
                                    and r["split"] == split and r["method"] == "identified_k_c_beta")
                               for draw in STUDY["draws"]])
        delta = physical - model
        out[split] = {"M2_mean": float(model.mean()), "identified_correct_form_mean": float(physical.mean()),
                      "physical_minus_M2_per_draw": delta.tolist(), "physical_wins": int(np.sum(delta < 0)),
                      "exact_two_sided_signflip_p": paired_p(delta)}
    report = {"protocol": STUDY["id"], "checkpoint_count": len(training),
              "evaluation_rows": len(rows), "by_split": out,
              "interpretation": "Correct-form baseline has known equation structure and 20 observed states; neural models use only the last state. No equal-information superiority claim."}
    frozen(root / "ANALYSIS.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.out)["by_split"], indent=2))
