"""Independent graph-system pilot with parameter and structural holdouts.

Synthetic scalar-coordinate springs, not measured data. R2 is used as a file
namespace for compatibility with the existing M0/M2/M4 trainer. Oracle
coefficients are written separately and are never loaded by training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .physics import graph, initial_state, simulate
from .train import fit
from .models import GraphDynamics, rollout

SPLITS = {"train": 48, "val": 16, "test": 16,
          "ood_parameters": 16, "ood_size": 16, "ood_topology": 16}
PROTOCOL = {"id": "GRAPH_PILOT14_V1", "seed": 281126, "steps": 201,
            "time_end": 10.0, "train_models": ["M0", "M2", "M4"],
            "optimizer_seeds": [11, 23], "iterations": 120,
            "primary_metric": "50_step_position_rmse_on_ordinary_test",
            "source": "locally_generated_synthetic_scalar_graph_not_physical"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen(path: Path, obj: object) -> None:
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"frozen file differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2, sort_keys=True))


def generate(root: Path, protocol: dict = PROTOCOL) -> dict:
    root = Path(root)
    frozen(root / "FROZEN_PROTOCOL.json", protocol)
    summary = {}
    oracle = {}
    for split, count in SPLITS.items():
        code = list(SPLITS).index(split)
        rng = np.random.default_rng(np.random.SeedSequence([protocol["seed"], code]))
        n = 8 if split in ("ood_size", "ood_topology") else 6
        topology = "ring" if split == "ood_topology" else "chain"
        edges = graph(topology, n)
        states, params, ids = [], [], []
        for i in range(count):
            if split == "ood_parameters":
                k, c, beta = rng.uniform(1.35, 1.65), rng.uniform(.22, .32), rng.uniform(.36, .5)
            else:
                k, c, beta = rng.uniform(.8, 1.2), rng.uniform(.05, .15), rng.uniform(.18, .32)
            y0 = initial_state(rng, n, amplitude=.55)
            _, state = simulate(y0, edges, "R2", steps=201,
                                override={"k": k, "c": c, "beta": beta, "delta_k": 0.0})
            if not np.isfinite(state).all():
                raise FloatingPointError("invalid reference")
            states.append(state.astype(np.float32))
            params.append([k, c, beta])
            ids.append(f"pilot14_{split}_{i:04d}")
        path = root / "data" / f"R2_{split}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            np.savez_compressed(path, states=np.stack(states), edges=edges, ids=np.array(ids),
                                dt=np.float32(10 / 200))
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["states"], np.stack(states)) or not np.array_equal(data["edges"], edges):
                raise ValueError(f"existing dataset differs: {path}")
        summary[split] = {"count": count, "nodes": n, "topology": topology,
                          "file_sha256": digest(path)}
        oracle[split] = {"ids": ids, "coefficients_k_c_beta": params}
    frozen(root / "data" / "manifest.json", {"protocol": protocol["id"], "splits": summary})
    frozen(root / "oracle" / "coefficients.json", oracle)
    return summary


def run(root: Path, protocol: dict = PROTOCOL) -> dict:
    root = Path(root)
    summary = generate(root, protocol)
    trained = []
    for seed in protocol["optimizer_seeds"]:
        for kind in protocol["train_models"]:
            path = root / "results" / "R2" / kind / f"seed_{seed}" / "model.pt"
            if not path.exists():
                _, info = fit(root, "R2", kind, seed=seed,
                              iterations=protocol["iterations"], out=root / "results")
            else:
                info = json.loads((path.parent / "train_summary.json").read_text())
            trained.append({"model": kind, "seed": seed, "checkpoint_sha256": digest(path),
                            "best_validation_mse": info["best_val_mse"]})
            print(f"trained {kind} seed={seed}", flush=True)
    frozen(root / "TRAINING_AUDIT.json", trained)

    rows = []
    torch.set_num_threads(1)
    for split in ("test", "ood_parameters", "ood_size", "ood_topology"):
        path = root / "data" / f"R2_{split}.npz"
        if digest(path) != summary[split]["file_sha256"]:
            raise ValueError("test data hash mismatch")
        with np.load(path, allow_pickle=False) as z:
            states = torch.from_numpy(z["states"])
            edges = torch.from_numpy(z["edges"].copy())
            dt = float(z["dt"])
        for rec in trained:
            ck = root / "results" / "R2" / rec["model"] / f"seed_{rec['seed']}" / "model.pt"
            if digest(ck) != rec["checkpoint_sha256"]:
                raise ValueError("checkpoint hash mismatch")
            payload = torch.load(ck, map_location="cpu", weights_only=True)
            model = GraphDynamics(payload["variant"], hidden=payload["hidden"]).eval()
            model.load_state_dict(payload["weights"])
            with torch.no_grad():
                pred = rollout(model, states[:, 0], edges, dt, 50)
            delta = (pred[:, 50, 0] - states[:, 50, 0]).numpy()
            rows.append({"split": split, "model": rec["model"], "seed": rec["seed"],
                         "position_rmse_50": float(np.sqrt(np.mean(delta ** 2))),
                         "per_trajectory_position_rmse_50": np.sqrt(np.mean(delta ** 2, axis=1)).tolist(),
                         "fitted_k": float(model.k.detach())})
    frozen(root / "ALL_RESULTS.json", rows)
    return {"datasets": summary, "trained": len(trained), "evaluations": len(rows), "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = run(a.out)
    print(json.dumps({"trained": report["trained"], "evaluations": report["evaluations"],
                      "test": [r for r in report["rows"] if r["split"] == "test"]}, indent=2))
