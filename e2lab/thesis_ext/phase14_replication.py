"""Independent prospective Duffing replication on ten new data draws.

The protocol is fixed in code. Training and checkpoint audit complete before any
test targets are loaded. This is locally generated synthetic evidence.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .duffing import Settings, generate, sha, train
from .orthogonal_baseline import evaluate_projected, train_projected
from .phase13_confirm import evaluate_selected
from .phase13_analyze import exact_sign_flip, cluster_bootstrap

PROTOCOL = {
    "id": "PHASE14_INDEPENDENT_DRAWS_V1",
    "draws": list(range(1501, 1511)),
    "optimizer_seeds": [11, 23],
    "models": ["hybrid", "hybrid_orth", "correct_form"],
    "updates": 160,
    "window": 10,
    "batch": 32,
    "anchors": 512,
    "forecast": 35,
    "selection": "validation_window_mse_only",
    "initialization": "observed_noisy_state",
    "source": "locally_generated_synthetic_Duffing_not_external_or_physical",
    "primary_endpoint": "draw_mean_35_step_position_RMSE_ordinary_test_orth_minus_hybrid",
    "secondary_endpoints": ["ood_excitation", "ood_parameters", "stiffness_error"],
    "analysis_unit": "independent_data_generation_draw",
}


def write_new(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"existing frozen artifact differs: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(tmp, path)


def run(root: Path) -> dict:
    root = Path(root)
    write_new(root / "FROZEN_PROTOCOL.json", PROTOCOL)
    audit = []
    for draw in PROTOCOL["draws"]:
        data = root / "datasets" / str(draw)
        manifest = generate(data, draw, Settings())
        ckdir = root / "checkpoints" / str(draw)
        for seed in PROTOCOL["optimizer_seeds"]:
            for model in PROTOCOL["models"]:
                rec = (train_projected(data, ckdir, seed, updates=160)
                       if model == "hybrid_orth"
                       else train(data, ckdir, model, seed, updates=160))
                ckpath = ckdir / f"{model}_seed{seed}.pt"
                if sha(ckpath) != rec["sha256"]:
                    raise ValueError("checkpoint integrity failure")
                audit.append({"draw": draw, "seed": seed, "model": model,
                              "checkpoint_sha256": rec["sha256"],
                              "validation_mse": rec["best_validation_mse"],
                              "train_sha256": manifest["files"]["train.npz"],
                              "val_sha256": manifest["files"]["val.npz"]})
            print(f"trained draw={draw} seed={seed}", flush=True)
    if len(audit) != 60:
        raise AssertionError("incomplete training matrix")
    write_new(root / "TRAINING_AUDIT.json", audit)

    # Test targets are first accessed after all 60 fits and the audit are frozen.
    rows = []
    for draw in PROTOCOL["draws"]:
        data = root / "datasets" / str(draw)
        ckdir = root / "checkpoints" / str(draw)
        for seed in PROTOCOL["optimizer_seeds"]:
            for model in ("hybrid", "correct_form"):
                rows.extend({**r, "draw": draw} for r in
                            evaluate_selected(data, ckdir, model, seed))
            orth = evaluate_projected(data, ckdir, seed,
                                      root / "evaluations" / str(draw) / str(seed),
                                      forecast=PROTOCOL["forecast"])
            rows.extend({**r, "model": "hybrid_orth", "draw": draw} for r in orth)
    write_new(root / "ALL_RESULTS.json", rows)

    primary = []
    by_split = {}
    for split in ("test", "ood_excitation", "ood_parameters"):
        delta = []
        mean_by_model = {name: [] for name in PROTOCOL["models"]}
        for draw in PROTOCOL["draws"]:
            scores = {}
            for model in PROTOCOL["models"]:
                vals = [r["rmse_position"] for r in rows if r["draw"] == draw
                        and r["split"] == split and r["model"] == model]
                if len(vals) != 2:
                    raise AssertionError("missing paired result")
                scores[model] = float(np.mean(vals))
                mean_by_model[model].append(scores[model])
            delta.append(scores["hybrid_orth"] - scores["hybrid"])
        if split == "test":
            primary = delta
        by_split[split] = {
            "draw_mean_rmse_position": {k: float(np.mean(v)) for k, v in mean_by_model.items()},
            "paired_draw_differences_orth_minus_hybrid": delta,
            "orth_wins": sum(x < 0 for x in delta),
            "exact_two_sided_signflip_p": exact_sign_flip(delta),
            "bootstrap_95pct_mean_difference": cluster_bootstrap(delta),
        }
    report = {"protocol": PROTOCOL["id"], "independent_draws": len(primary),
              "trained_checkpoints": len(audit), "evaluated_model_split_records": len(rows),
              "primary_endpoint": by_split["test"], "by_split": by_split,
              "interpretation": "Synthetic replication; p-values describe this fixed test, not general physical validity. Secondary splits are exploratory."}
    write_new(root / "ANALYSIS.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(run(args.out)["primary_endpoint"], indent=2), flush=True)
