"""Phase 19: misspecified-physics control on the frozen Phase 18 draws.

The physical baseline is deliberately given the WRONG force form (linear spring and
damper only, no cubic term). Coefficients (k, c) are fitted by ridge least squares on
the training split of each draw and the ridge penalty is chosen on validation step-50
position MSE, exactly as in Phase 18. Nothing is retrained: the M2 and correct-form
results are read back from the frozen Phase 18 records after their hashes are checked.
Held-out splits are read only after the fitted coefficients are written to disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .extended_graph_pilot import digest, frozen
from .shared_physics18 import PROTOCOL as P18, SPLITS, design, exact_p, load, physics_predict

PROTOCOL = {
    "id": "MISSPEC_PHYSICS19_V1",
    "inputs": "external_bench/shared_physics18 (frozen Phase 18 draws, checkpoints and records, read only)",
    "draws": P18["draws"], "origin": P18["origin"], "forecast": P18["forecast"],
    "ridge_grid": P18["ridge_grid"], "coefficient_clip": [0.0, 3.0],
    "method": "misspecified_linear_k_c_only",
    "comparators": ["M2 (mean of optimizer seeds 11 and 23)", "shared_correct_form (Phase 18)"],
    "primary": "ordinary_test_draw_mean_step50_position_RMSE_misspecified_minus_M2",
    "secondary": ["same for ood_parameters, ood_size, ood_topology",
                  "misspecified minus shared_correct_form on every split"],
    "test": "exact two-sided sign-flip over the 10 draw-level differences",
    "no_retraining": True,
    "claim_limits": "Synthetic, noise-free, fully observed. The wrong form is one specific omission (cubic term). "
                    "No external data, physical measurement or independent reproduction.",
}


def fit_linear(folder: Path) -> dict:
    train, edges, dt = load(folder, "train")
    val, ve, vd = load(folder, "val")
    if not np.array_equal(edges, ve) or abs(dt - vd) > 1e-7:
        raise ValueError("train/val mismatch")
    x, y = design(train, edges, dt)
    x = x[:, :2]
    out = []
    for ridge in PROTOCOL["ridge_grid"]:
        k, c = np.linalg.solve(x.T @ x + ridge * np.eye(2), x.T @ y)
        coeff = np.clip([k, c], *PROTOCOL["coefficient_clip"]).tolist() + [0.0]
        pred = physics_predict(val, edges, dt, coeff)
        truth = val[:, PROTOCOL["origin"]:PROTOCOL["origin"] + PROTOCOL["forecast"] + 1]
        out.append({"ridge": ridge, "coefficients": coeff,
                    "val_position_mse_50": float(np.mean((pred[:, -1, 0] - truth[:, -1, 0]) ** 2))})
    return {"chosen": min(out, key=lambda r: r["val_position_mse_50"]), "candidates": out,
            "train_sha256": digest(folder / "data" / "R2_train.npz"),
            "val_sha256": digest(folder / "data" / "R2_val.npz")}


def run(root: Path, source: Path) -> dict:
    root, source = Path(root), Path(source)
    frozen(root / "FROZEN_PROTOCOL.json", PROTOCOL)
    # inputs must be the frozen Phase 18 evidence
    manifest = json.loads((source / "EVIDENCE_MANIFEST.json").read_text())
    for item in manifest["artifacts"]:
        if item["path"] in ("ALL_RESULTS.json", "FROZEN_PROTOCOL.json", "TRAINING_AUDIT.json"):
            if digest(source / item["path"]) != item["sha256"]:
                raise ValueError(f"Phase 18 input changed: {item['path']}")
    p18 = json.loads((source / "ALL_RESULTS.json").read_text())
    for draw in PROTOCOL["draws"]:
        folder = source / "draws" / str(draw)
        fitted = fit_linear(folder)
        frozen(root / "draws" / str(draw) / "MISSPEC_TRAINING.json", fitted)
    rows = []
    for draw in PROTOCOL["draws"]:
        folder = source / "draws" / str(draw)
        fitted = json.loads((root / "draws" / str(draw) / "MISSPEC_TRAINING.json").read_text())
        data_manifest = json.loads((folder / "data" / "manifest.json").read_text())
        for split in SPLITS:
            path = folder / "data" / f"R2_{split}.npz"
            if digest(path) != data_manifest["splits"][split]["file_sha256"]:
                raise ValueError("heldout data hash mismatch")
            states, edges, dt = load(folder, split)
            o, n = PROTOCOL["origin"], PROTOCOL["forecast"]
            truth = states[:, o:o + n + 1]
            pred = physics_predict(states, edges, dt, fitted["chosen"]["coefficients"])
            err = pred[:, -1, 0] - truth[:, -1, 0]
            rows.append({"draw": draw, "split": split, "method": "misspecified_linear",
                         "position_rmse_50": float(np.sqrt(np.mean(err ** 2))),
                         "per_trajectory_rmse_50": np.sqrt(np.mean(err ** 2, axis=1)).tolist()})
            out = root / "predictions" / str(draw) / split / "misspecified_linear.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                with np.load(out, allow_pickle=False) as z:
                    if not np.array_equal(z["prediction"], pred):
                        raise ValueError("frozen predictions changed")
            else:
                np.savez_compressed(out, prediction=pred, reference=truth, edges=edges, dt=np.float32(dt))
    frozen(root / "ALL_RESULTS.json", rows)
    return analyse(root, rows, p18)


def analyse(root: Path, rows: list, p18: list) -> dict:
    def value(r, draw, split, method):
        return next(x["position_rmse_50"] for x in r if x["draw"] == draw and x["split"] == split and x["method"] == method)
    by_split = {}
    for split in SPLITS:
        mis = np.array([value(rows, d, split, "misspecified_linear") for d in PROTOCOL["draws"]])
        m2 = np.array([np.mean([value(p18, d, split, "M2_s11"), value(p18, d, split, "M2_s23")]) for d in PROTOCOL["draws"]])
        cf = np.array([value(p18, d, split, "shared_correct_form") for d in PROTOCOL["draws"]])
        by_split[split] = {
            "misspecified_mean": float(mis.mean()), "M2_mean": float(m2.mean()), "shared_correct_form_mean": float(cf.mean()),
            "misspecified_minus_M2_per_draw": (mis - m2).tolist(), "M2_wins": int(np.sum(m2 < mis)),
            "misspecified_minus_M2_signflip_p": exact_p(mis - m2),
            "misspecified_minus_correct_form_per_draw": (mis - cf).tolist(), "correct_form_wins": int(np.sum(cf < mis)),
            "misspecified_minus_correct_form_signflip_p": exact_p(mis - cf)}
    report = {"protocol": PROTOCOL["id"], "evaluation_records": len(rows), "by_split": by_split,
              "limitations": PROTOCOL["claim_limits"]}
    frozen(root / "ANALYSIS.json", report)
    return report


def inventory(root: Path):
    return [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "EVIDENCE_MANIFEST.json"]


def seal(root: Path) -> None:
    path = root / "EVIDENCE_MANIFEST.json"
    if path.exists():
        raise ValueError("manifest already frozen")
    path.write_text(json.dumps({"protocol": PROTOCOL["id"], "artifacts": inventory(root)}, indent=2))


def verify(root: Path, source: Path) -> dict:
    """Check artifact hashes, then recompute every RMSE from the raw prediction arrays."""
    root, source = Path(root), Path(source)
    record = json.loads((root / "EVIDENCE_MANIFEST.json").read_text())
    if record["protocol"] != PROTOCOL["id"] or record["artifacts"] != inventory(root):
        raise ValueError("artifact integrity mismatch")
    rows = json.loads((root / "ALL_RESULTS.json").read_text())
    if len(rows) != len(PROTOCOL["draws"]) * len(SPLITS):
        raise ValueError("incomplete evaluation")
    worst = 0.0
    for r in rows:
        with np.load(root / "predictions" / str(r["draw"]) / r["split"] / "misspecified_linear.npz") as z:
            err = z["prediction"][:, -1, 0] - z["reference"][:, -1, 0]
        worst = max(worst, abs(float(np.sqrt(np.mean(err ** 2))) - r["position_rmse_50"]))
    if worst > 1e-9:
        raise ValueError(f"RMSE does not recompute: {worst}")
    again = analyse_dry(rows, json.loads((source / "ALL_RESULTS.json").read_text()))
    if again != json.loads((root / "ANALYSIS.json").read_text()):
        raise ValueError("analysis does not recompute")
    return {"verified": True, "artifacts": len(record["artifacts"]), "max_rmse_recompute_error": worst}


def analyse_dry(rows, p18):
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        return analyse(Path(t), rows, p18)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=Path("external_bench/shared_physics18"))
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        print(json.dumps(verify(a.out, a.source), indent=2))
    elif a.seal:
        seal(a.out); print("sealed")
    else:
        print(json.dumps(run(a.out, a.source)["by_split"], indent=2))
