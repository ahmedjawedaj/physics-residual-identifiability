"""Prospective independent-draw graph replication of pilot conditions."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .extended_graph_pilot import PROTOCOL, frozen, run

STUDY = {"id": "GRAPH_REPLICATION15_V1", "draw_seeds": list(range(281200, 281210)),
         "pilot_protocol": {**PROTOCOL, "id": "GRAPH_REPLICATION15_DRAW_V1"},
         "primary_endpoint": "ordinary_test_draw_mean_step50_position_rmse_M2_minus_M0",
         "secondary": ["M2_minus_M4", "ood_parameters", "ood_size", "ood_topology"],
         "unit": "independent_data_generation_draw", "train_selection": "validation_only",
         "scope": "synthetic_scalar_graph_not_external_or_physical"}


def exact_p(delta: list[float]) -> float:
    values = np.asarray(delta, dtype=float)
    observed = abs(values.mean())
    return float(np.mean([abs(np.mean(values * np.asarray(signs))) >= observed - 1e-12
                          for signs in itertools.product((-1, 1), repeat=len(values))]))


def analyze(results: list[dict]) -> dict:
    conditions = ("test", "ood_parameters", "ood_size", "ood_topology")
    out = {}
    for condition in conditions:
        paired = {m: [] for m in ("M0", "M2", "M4")}
        for seed in STUDY["draw_seeds"]:
            rows = results[STUDY["draw_seeds"].index(seed)]["rows"]
            for model in paired:
                values = [r["position_rmse_50"] for r in rows
                          if r["split"] == condition and r["model"] == model]
                if len(values) != 2:
                    raise ValueError("incomplete paired model/seed matrix")
                paired[model].append(float(np.mean(values)))
        delta = np.asarray(paired["M2"]) - np.asarray(paired["M0"])
        rng = np.random.default_rng(281125 + conditions.index(condition))
        boot = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
        out[condition] = {"draw_mean_by_model": {m: float(np.mean(vals)) for m, vals in paired.items()},
                          "M2_minus_M0_per_draw": delta.tolist(),
                          "M2_wins_vs_M0": int(np.sum(delta < 0)),
                          "paired_exact_two_sided_signflip_p": exact_p(delta.tolist()),
                          "bootstrap_95pct_difference": np.quantile(boot, [.025, .975]).tolist(),
                          "M2_wins_vs_M4": int(np.sum(np.asarray(paired["M2"]) < np.asarray(paired["M4"])))}
    return out


def main(root: Path) -> dict:
    root = Path(root)
    frozen(root / "FROZEN_PROTOCOL.json", STUDY)
    results = []
    for seed in STUDY["draw_seeds"]:
        protocol = {**STUDY["pilot_protocol"], "seed": seed}
        result = run(root / "draws" / str(seed), protocol)
        results.append(result)
        print(f"completed independent graph draw {seed}", flush=True)
    analysis = {"protocol": STUDY["id"], "independent_draws": len(results),
                "trained_checkpoints": sum(x["trained"] for x in results),
                "evaluation_records": sum(x["evaluations"] for x in results),
                "by_condition": analyze(results),
                "limitations": "Synthetic draw replication with shared mechanism; secondary tests exploratory. Two optimizer seeds within a draw are not independent data replicates."}
    frozen(root / "ANALYSIS.json", analysis)
    return analysis


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = main(args.out)
    print(json.dumps({"draws": result["independent_draws"],
                      "primary": result["by_condition"]["test"]}, indent=2))
