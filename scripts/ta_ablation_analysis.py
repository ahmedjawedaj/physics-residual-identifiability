"""Summary of the factor ablation (TA_ABLATE_V1) next to the default (TA_VALSWEEP_V1) and full (TA_SCALED_V1) setups.
Writes results/ta_ablation_sweep/ABLATION_ANALYSIS.json and a .sha256. Exploratory."""
import glob, hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
SPL = ["test", "ood_energy", "ood_size", "ood_topology"]
WRONG = 0.10


def load(pattern):
    return [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(root / pattern)))]


abl = load("results/ta_ablation_sweep/runs/*.json")
default = [r for r in json.loads((root / "results/ta_validation_sweep/all_runs.json").read_text()) if r["regime"] in ("R1", "R2")]
full = json.loads((root / "results/ta_scaled_sweep/all_runs.json").read_text())
for r in default:
    r["condition"] = "default"
for r in full:
    r["condition"] = "full"
allruns = abl + default + full
ORDER = ["default", "width", "updates", "data", "width_updates", "updates_data", "width_data", "full"]
FACT = {"default": [], "width": ["width"], "updates": ["updates"], "data": ["data"], "width_updates": ["width", "updates"],
        "updates_data": ["updates", "data"], "width_data": ["width", "data"], "full": ["width", "updates", "data"]}
out = {"protocol_sha256": json.loads((root / "results/ta_ablation_sweep/PROTOCOL.json").read_text())["sha256"],
       "definitions": {"wrong": "stiffness error above %s" % WRONG, "selection": "lowest validation MSE among M4 at 5 penalties, per condition, regime and seed",
                       "width": "hidden 16 to 64", "updates": "160 to 720", "data": "200 to 1000 training trajectories"}, "conditions": {}}
for cond in ORDER:
    out["conditions"][cond] = {"changed": FACT[cond]}
    for reg in ("R1", "R2"):
        rr = [r for r in allruns if r["condition"] == cond and r["regime"] == reg]
        m0 = {r["seed"]: r for r in rr if r["variant"] == "M0"}
        sel, errs, beat = {}, [], 0
        for s in range(41, 46):
            c = [r for r in rr if r["variant"] == "M4" and r["seed"] == s]
            assert len(c) == 5, (cond, reg, s, len(c))
            b = min(c, key=lambda r: r["validation_mse"])
            sel[str(b["lambda"])] = sel.get(str(b["lambda"]), 0) + 1
            errs.append(abs(b["fitted_k"] - 1.0))
            beat += all(b["splits"][sp]["q_rmse_50"] < m0[s]["splits"][sp]["q_rmse_50"] for sp in SPL)
        out["conditions"][cond][reg] = {"selected_by_validation_counts": sel, "validation_selected_stiffness_errors": errs,
                                         "validation_selected_mean_stiffness_error": sum(errs) / 5,
                                         "validation_selected_stiffness_wrong_runs": sum(e > WRONG for e in errs),
                                         "validation_selected_beats_m0_all_splits_seeds_of_5": beat}
text = json.dumps(out, indent=1, sort_keys=True)
dest = root / "results/ta_ablation_sweep/ABLATION_ANALYSIS.json"
dest.write_text(text)
dest.with_suffix(".sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "  ABLATION_ANALYSIS.json\n")
print("cond            R1 wrong  R2 wrong  R2 picks")
for c in ORDER:
    a, b = out["conditions"][c]["R1"], out["conditions"][c]["R2"]
    print(f"{c:15s} {a['validation_selected_stiffness_wrong_runs']}/5      {b['validation_selected_stiffness_wrong_runs']}/5      {b['selected_by_validation_counts']}")
