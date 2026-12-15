"""Prospective graph study with noisy observations and independent shifts.

Fits only measured train/validation states. Clean targets and coefficients are
stored under oracle and opened only after every checkpoint is audited.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from .extended_graph_pilot import digest, frozen
from .models import GraphDynamics, rollout
from .physics import graph, initial_state, simulate
from .train import fit

SPLITS = {"train": 64, "val": 16, "test": 16, "ood_noise": 16,
          "ood_parameters": 16, "ood_energy": 16, "ood_size": 16, "ood_topology": 16}
PROTOCOL = {"id": "GRAPH_NOISE16_V1", "dataset_seeds": list(range(301601, 301606)),
            "optimizer_seeds": [11, 23], "models": ["M0", "M2", "M4"],
            "updates": 120, "steps": 201, "dt": .05,
            "train_noise_std": .01, "ood_noise_std": .06,
            "primary": "ordinary_observed_initial_50_step_position_rmse_M2_minus_M0",
            "source": "locally_generated_scalar_graph_synthetic_not_real_world"}


def generate(root: Path, seed: int) -> dict:
    root = Path(root)
    spec = {**PROTOCOL, "dataset_seed": seed}
    frozen(root / "FROZEN_PROTOCOL.json", spec)
    entries, oracle = {}, {}
    for index, (split, count) in enumerate(SPLITS.items()):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index + 91]))
        nodes = 8 if split in ("ood_size", "ood_topology") else 6
        topology = "ring" if split == "ood_topology" else "chain"
        edges = graph(topology, nodes)
        observed, truth, coefficients, ids = [], [], [], []
        for i in range(count):
            if split == "ood_parameters":
                k, c, beta = rng.uniform(1.35, 1.65), rng.uniform(.22, .32), rng.uniform(.36, .5)
            else:
                k, c, beta = rng.uniform(.8, 1.2), rng.uniform(.05, .15), rng.uniform(.18, .32)
            amplitude = 1.1 if split == "ood_energy" else .55
            initial = initial_state(rng, nodes, amplitude=amplitude)
            _, state = simulate(initial, edges, "R2", steps=PROTOCOL["steps"],
                                override={"k": k, "c": c, "beta": beta, "delta_k": 0.0})
            sigma = PROTOCOL["ood_noise_std"] if split == "ood_noise" else PROTOCOL["train_noise_std"]
            state = state.astype(np.float32)
            measured = (state + rng.normal(0, sigma, state.shape)).astype(np.float32)
            if not np.isfinite(measured).all():
                raise FloatingPointError("invalid observation")
            truth.append(state); observed.append(measured); coefficients.append([k, c, beta])
            ids.append(f"noise16_{seed}_{split}_{i:04d}")
        data_path = root / "data" / f"R2_{split}.npz"
        oracle_path = root / "oracle" / f"R2_{split}.npz"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        oracle_path.parent.mkdir(parents=True, exist_ok=True)
        if not data_path.exists():
            np.savez_compressed(data_path, states=np.stack(observed), edges=edges,
                                ids=np.array(ids), dt=np.float32(PROTOCOL["dt"]))
        if not oracle_path.exists():
            np.savez_compressed(oracle_path, reference=np.stack(truth),
                                coefficients=np.asarray(coefficients), ids=np.array(ids))
        with np.load(data_path, allow_pickle=False) as z:
            if not np.array_equal(z["states"], np.stack(observed)) or not np.array_equal(z["edges"], edges):
                raise ValueError("existing data changed")
        with np.load(oracle_path, allow_pickle=False) as z:
            if not np.array_equal(z["reference"], np.stack(truth)):
                raise ValueError("existing oracle changed")
        entries[split] = {"count": count, "nodes": nodes, "topology": topology,
                          "measured_sha256": digest(data_path), "oracle_sha256": digest(oracle_path),
                          "noise_std": sigma}
    frozen(root / "DATA_MANIFEST.json", entries)
    return entries


def exact_signflip(values: list[float]) -> float:
    d = np.asarray(values)
    observed = abs(d.mean())
    return float(np.mean([abs(np.mean(d * s)) >= observed - 1e-12
                          for s in itertools.product((-1, 1), repeat=len(d))]))


def run(root: Path) -> dict:
    root = Path(root)
    frozen(root / "FROZEN_PROTOCOL.json", PROTOCOL)
    all_rows = []
    for draw in PROTOCOL["dataset_seeds"]:
        draw_root = root / "draws" / str(draw)
        manifest = generate(draw_root, draw)
        trained = []
        for seed in PROTOCOL["optimizer_seeds"]:
            for model in PROTOCOL["models"]:
                ckdir = draw_root / "results" / "R2" / model / f"seed_{seed}"
                ck = ckdir / "model.pt"
                if not ck.exists():
                    _, info = fit(draw_root, "R2", model, seed=seed,
                                  iterations=PROTOCOL["updates"], out=draw_root / "results")
                else:
                    info = json.loads((ckdir / "train_summary.json").read_text())
                trained.append({"model": model, "seed": seed, "sha256": digest(ck),
                                "validation_mse": info["best_val_mse"],
                                "train_sha256": manifest["train"]["measured_sha256"],
                                "val_sha256": manifest["val"]["measured_sha256"]})
        frozen(draw_root / "TRAINING_AUDIT.json", trained)
        rows = []
        torch.set_num_threads(1)
        for split in list(SPLITS)[2:]:
            data_file = draw_root / "data" / f"R2_{split}.npz"
            oracle_file = draw_root / "oracle" / f"R2_{split}.npz"
            if digest(data_file) != manifest[split]["measured_sha256"] or digest(oracle_file) != manifest[split]["oracle_sha256"]:
                raise ValueError("evaluation file hash mismatch")
            with np.load(data_file, allow_pickle=False) as z:
                observed = torch.from_numpy(z["states"])
                edges = torch.from_numpy(z["edges"].copy())
                ids = list(map(str, z["ids"]))
                dt = float(z["dt"])
            with np.load(oracle_file, allow_pickle=False) as z:
                reference = torch.from_numpy(z["reference"])
                if ids != list(map(str, z["ids"])):
                    raise ValueError("measurement/target ID mismatch")
            for rec in trained:
                ck = draw_root / "results" / "R2" / rec["model"] / f"seed_{rec['seed']}" / "model.pt"
                if digest(ck) != rec["sha256"]:
                    raise ValueError("checkpoint mismatch")
                payload = torch.load(ck, map_location="cpu", weights_only=True)
                model = GraphDynamics(payload["variant"], hidden=payload["hidden"]).eval()
                model.load_state_dict(payload["weights"])
                with torch.no_grad():
                    prediction = rollout(model, observed[:, 0], edges, dt, 50)
                error = (prediction[:, 50] - reference[:, 50]).numpy()
                rows.append({"draw": draw, "split": split, "model": rec["model"],
                             "optimizer_seed": rec["seed"],
                             "position_rmse_50": float(np.sqrt(np.mean(error[:, 0] ** 2))),
                             "velocity_rmse_50": float(np.sqrt(np.mean(error[:, 1] ** 2))),
                             "per_trajectory_position_rmse": np.sqrt(np.mean(error[:, 0] ** 2, axis=1)).tolist()})
        frozen(draw_root / "ALL_RESULTS.json", rows)
        all_rows.extend(rows)
        print(f"completed noise/shift draw {draw}", flush=True)
    frozen(root / "ALL_RESULTS.json", all_rows)
    conditions = list(SPLITS)[2:]
    report = {}
    for split in conditions:
        scores = {m: [] for m in PROTOCOL["models"]}
        for draw in PROTOCOL["dataset_seeds"]:
            for model in scores:
                vals = [r["position_rmse_50"] for r in all_rows if r["draw"] == draw
                        and r["split"] == split and r["model"] == model]
                if len(vals) != 2:
                    raise ValueError("incomplete evaluation")
                scores[model].append(float(np.mean(vals)))
        difference = np.asarray(scores["M2"]) - np.asarray(scores["M0"])
        report[split] = {"mean_by_model": {m: float(np.mean(v)) for m, v in scores.items()},
                         "M2_minus_M0_by_draw": difference.tolist(),
                         "M2_wins": int(np.sum(difference < 0)),
                         "exact_two_sided_signflip_p": exact_signflip(difference.tolist())}
    result = {"protocol": PROTOCOL["id"], "draws": len(PROTOCOL["dataset_seeds"]),
              "trajectories": len(PROTOCOL["dataset_seeds"]) * sum(SPLITS.values()),
              "checkpoints": len(PROTOCOL["dataset_seeds"]) * 6,
              "evaluation_rows": len(all_rows), "by_split": report,
              "limits": "Synthetic study. Five independent draws; secondary conditions exploratory. Shared k cannot identify per-trajectory k."}
    frozen(root / "ANALYSIS.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out)
    print(json.dumps({"counts": [result["draws"], result["trajectories"], result["checkpoints"]],
                      "ordinary": result["by_split"]["test"]}, indent=2))
