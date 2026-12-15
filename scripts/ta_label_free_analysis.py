"""Analysis of the label-free diagnostic study (TA_LABELFREE_V1). Writes results/ta_label_free/LABEL_FREE_ANALYSIS.json and .sha256. Exploratory."""
import glob, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
d = root / "results/ta_label_free"
proto = json.loads((d / "PROTOCOL.json").read_text())
P = proto["protocol"]
TAN = P["tangent_stiffness"]
runs = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(d / "runs/*.json")))]
assert len(runs) == 100
for r in runs:
    r["err"] = abs(r["fitted_k"] - TAN[r["regime"]])
    r["D"] = abs(r["residual_slope"])
    r["wrong"] = r["err"] > 0.10
    r["flag"] = r["D"] > 0.10


def auc(score, positive):
    """Probability that a random positive has a higher score than a random negative (ties count half)."""
    s = np.asarray(score, float); y = np.asarray(positive, bool)
    if y.all() or (~y).all():
        return None
    rk = rankdata(s)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def conf(rs):
    return {"flag_and_wrong": sum(r["flag"] and r["wrong"] for r in rs), "flag_not_wrong": sum(r["flag"] and not r["wrong"] for r in rs),
            "no_flag_wrong": sum((not r["flag"]) and r["wrong"] for r in rs), "no_flag_not_wrong": sum((not r["flag"]) and not r["wrong"] for r in rs), "n": len(rs)}


sel = []
for reg in P["regimes"]:
    for s in P["seeds"]:
        c = [r for r in runs if r["regime"] == reg and r["seed"] == s]
        assert len(c) == 5
        sel.append(min(c, key=lambda r: r["validation_mse"]))

out = {"protocol_sha256": proto["sha256"],
       "reproducibility": {"max_abs_fitted_k_difference": max(abs(r["fitted_k"] - r["stored_fitted_k"]) for r in runs),
                           "mismatches_above_1e-5": sum(abs(r["fitted_k"] - r["stored_fitted_k"]) > 1e-5 for r in runs)},
       "spearman_D_vs_error_all": {"rho": float(spearmanr([r["D"] for r in runs], [r["err"] for r in runs])[0]), "n": len(runs)},
       "spearman_D_vs_error_by_regime": {reg: float(spearmanr([r["D"] for r in runs if r["regime"] == reg], [r["err"] for r in runs if r["regime"] == reg])[0]) for reg in P["regimes"]},
       "confusion_all_100": conf(runs), "confusion_validation_selected_20": conf(sel),
       "confusion_by_regime_all": {reg: conf([r for r in runs if r["regime"] == reg]) for reg in P["regimes"]},
       "validation_selected_flagged_by_regime": {reg: sum(r["flag"] for r in sel if r["regime"] == reg) for reg in P["regimes"]},
       "validation_selected_wrong_by_regime": {reg: sum(r["wrong"] for r in sel if r["regime"] == reg) for reg in P["regimes"]},
       "auc_validation_mse_higher_means_wrong": auc([r["validation_mse"] for r in runs], [r["wrong"] for r in runs]),
       "auc_D_for_wrong": auc([r["D"] for r in runs], [r["wrong"] for r in runs]),
       "max_abs_D_minus_error": max(abs(r["D"] - r["err"]) for r in runs),
       "max_abs_keff_minus_tangent": max(abs(r["k_eff"] - TAN[r["regime"]]) for r in runs),
       "max_abs_keff_minus_tangent_by_regime": {reg: max(abs(r["k_eff"] - TAN[reg]) for r in runs if r["regime"] == reg) for reg in P["regimes"]},
       "definitions": {"D": "|residual linear slope at origin|, model only", "wrong": "stiffness error above 0.1", "flag": "D above 0.1"}}
text = json.dumps(out, indent=1, sort_keys=True)
dest = d / "LABEL_FREE_ANALYSIS.json"
dest.write_text(text)
dest.with_suffix(".sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "  LABEL_FREE_ANALYSIS.json\n")
print(text)
