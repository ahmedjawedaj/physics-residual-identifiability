"""Analysis added after review feedback of 10 Dec 2026 (exploratory, no new training).

Reads existing result files only and writes new files. Nothing already sealed is changed.

Part A  Stiffness error against forecast error, including the three out-of-distribution splits.
        Sources: results/evaluation.json (60 checkpoints, four splits) and the base-protocol
        jobs of runs/phase22/models (ten data draws, test split only).
Part C  Fresh-seed sweep (results/ta_validation_sweep, five new optimizer seeds, five penalties, four regimes,
        test and three OOD splits). Penalty chosen on validation only.
Part B  Penalty chosen on validation loss. For each (draw, regime, k_init) the candidates are
        M2 (penalty 0) and M4 with penalty 0.01, 0.1 and 1. The one with the lowest validation
        loss is "selected". Test error is read only afterwards.

Stiffness error is |fitted k - generating tangent stiffness at the origin|, with tangent
stiffness 1.0 in R0 to R2 and 1.3 in R3. Forecast error is the open-loop position RMSE at step 50.

Usage: python3 scripts/ta_feedback_analysis.py [project_root]
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
TANGENT = {"R0": 1.0, "R1": 1.0, "R2": 1.0, "R3": 1.3}
WRONG = 0.10
SPLITS = ["test", "ood_energy", "ood_size", "ood_topology"]


def rank(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 4:
        return None
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------- Part A, original checkpoints
ev = json.loads((root / "results" / "evaluation.json").read_text())
orig = [dict(r) for r in ev if r["k_estimate"] is not None]
for r in orig:
    r["x"] = abs(r["k_estimate"] - TANGENT[r["regime"]])
    r["y"] = r["q_rmse_50"]

partA = {}
for split in SPLITS:
    per_regime = {}
    for reg in ("R0", "R1", "R2", "R3"):
        rr = [r for r in orig if r["split"] == split and r["regime"] == reg]
        base = float(np.mean([r["y"] for r in rr if r["model"] == "M0"]))
        hyb = [r for r in rr if r["model"] in ("M2", "M4")]
        wb = [r for r in hyb if r["x"] > WRONG and r["y"] < base]
        per_regime[reg] = {
            "n_points": len(rr),
            "spearman_all_models": spearman([r["x"] for r in rr], [r["y"] for r in rr]),
            "m0_mean_forecast_error": base,
            "hybrid_total": len(hyb),
            "hybrid_stiffness_wrong": sum(r["x"] > WRONG for r in hyb),
            "hybrid_stiffness_wrong_and_forecast_better_than_m0": len(wb),
            "m2_mean_stiffness_error": float(np.mean([r["x"] for r in rr if r["model"] == "M2"])),
            "m2_mean_forecast_error": float(np.mean([r["y"] for r in rr if r["model"] == "M2"])),
        }
    partA[split] = per_regime

# ---------------- Part A, Phase 22 base jobs
jobs = []
for d in glob.glob(str(root / "runs" / "phase22" / "models" / "*" / "*" / "eval.json")):
    e = json.loads(Path(d).read_text())
    done = json.loads(Path(d.replace("eval.json", "done.json")).read_text())
    sp = e["spec"]
    if sp["seed"] != 11 or "noise" in sp or "k_lr_mult" in sp["hp"]:
        continue
    if sp["hp"]["lr"] != 0.012 or sp["hp"]["iterations"] != 180 or sp["n_train"] != 200:
        continue
    jobs.append({
        "draw": sp["draw"], "regime": sp["regime"], "method": sp["method"], "k_init": sp["k_init"],
        "penalty": sp["hp"].get("penalty"), "fitted_k": e["fitted_k"],
        "val": done["best_validation"], "y": e["sets"]["test"]["pos_rmse"]["50"],
    })
for j in jobs:
    j["x"] = None if j["fitted_k"] is None else abs(j["fitted_k"] - TANGENT[j["regime"]])

p22 = [j for j in jobs if j["regime"] in ("R1", "R2") and j["x"] is not None
       and (j["method"] != "M4" or j["penalty"] == 0.01)]
m0 = {(j["draw"], j["regime"]): j["y"] for j in p22 if j["method"] == "M0"}
partA_p22 = {"n_base_jobs_loaded": len(jobs)}
for reg in ("R1", "R2"):
    per = {}
    for m in ("M0", "M2", "M4", "M5"):
        rr = [j for j in p22 if j["regime"] == reg and j["method"] == m]
        if not rr:
            continue
        wrong = [j for j in rr if j["x"] > WRONG]
        better = [j for j in wrong if (j["draw"], reg) in m0 and j["y"] < m0[(j["draw"], reg)]]
        per[m] = {
            "n_jobs": len(rr),
            "mean_stiffness_error": float(np.mean([j["x"] for j in rr])),
            "geomean_forecast_error": float(np.exp(np.mean([np.log(j["y"]) for j in rr]))),
            "jobs_stiffness_wrong": len(wrong),
            "jobs_stiffness_wrong_and_forecast_better_than_m0_same_draw": len(better),
        }
    rr = [j for j in p22 if j["regime"] == reg and j["method"] in ("M2", "M4", "M5")]
    per["spearman_m2_m4_m5"] = spearman([j["x"] for j in rr], [j["y"] for j in rr])
    for m in ("M2", "M4", "M5"):
        r2 = [j for j in rr if j["method"] == m]
        per["spearman_" + m + "_alone"] = spearman([j["x"] for j in r2], [j["y"] for j in r2])
    partA_p22[reg] = per

# ---------------- Part B, validation-selected penalty
cand = {}
for j in jobs:
    if j["regime"] not in ("R1", "R2") or j["method"] not in ("M2", "M4") or j["x"] is None:
        continue
    lam = 0.0 if j["method"] == "M2" else j["penalty"]
    cand.setdefault((j["draw"], j["regime"], j["k_init"]), {})[lam] = j
LAMS = [0.0, 0.01, 0.1, 1.0]
partB = {}
for reg in ("R1", "R2"):
    groups = [g for (d, r, k), g in cand.items() if r == reg and all(l in g for l in LAMS)]
    fixed = {}
    for lam in LAMS:
        fixed[str(lam)] = {
            "mean_validation_loss": float(np.mean([g[lam]["val"] for g in groups])),
            "mean_stiffness_error": float(np.mean([g[lam]["x"] for g in groups])),
            "geomean_forecast_error": float(np.exp(np.mean([np.log(g[lam]["y"]) for g in groups]))),
        }
    sv = [min(LAMS, key=lambda l: g[l]["val"]) for g in groups]
    st = [min(LAMS, key=lambda l: g[l]["y"]) for g in groups]
    cnt = lambda sel: {str(l): sum(s == l for s in sel) for l in LAMS}
    partB[reg] = {
        "n_groups": len(groups),
        "fixed_penalty": fixed,
        "selected_by_validation_counts": cnt(sv),
        "selected_by_test_counts_for_contrast": cnt(st),
        "val_selected_mean_stiffness_error": float(np.mean([g[s]["x"] for g, s in zip(groups, sv)])),
        "val_selected_geomean_forecast_error": float(np.exp(np.mean([np.log(g[s]["y"]) for g, s in zip(groups, sv)]))),
        "share_val_selected_stiffness_wrong": float(np.mean([g[s]["x"] > WRONG for g, s in zip(groups, sv)])),
    }

# ---------------- Part C, fresh-seed validation-selected sweep (e2lab/ta_validation_sweep.py)
sw_path = root / "results" / "ta_validation_sweep" / "all_runs.json"
sweep = json.loads(sw_path.read_text())
proto = json.loads((root / "results" / "ta_validation_sweep" / "PROTOCOL.json").read_text())
SEEDS = proto["protocol"]["seeds"]
SLAMS = proto["protocol"]["lambdas"]
sw = {(r["regime"], r["variant"], r["lambda"], r["seed"]): r for r in sweep}
for r in sweep:
    r["x"] = None if r["fitted_k"] is None else abs(r["fitted_k"] - TANGENT[r["regime"]])
partC = {"protocol_sha256": proto["sha256"], "n_runs": len(sweep), "seeds": SEEDS, "lambdas": SLAMS}
selected = []  # (regime, seed, lam)
for reg in ("R0", "R1", "R2", "R3"):
    fixed = {}
    for lam in SLAMS:
        rr = [sw[(reg, "M4", lam, s)] for s in SEEDS]
        fixed[str(lam)] = {
            "mean_validation_mse": float(np.mean([r["validation_mse"] for r in rr])),
            "mean_stiffness_error": float(np.mean([r["x"] for r in rr])),
            "geomean_q_rmse_50_test": float(np.exp(np.mean([np.log(r["splits"]["test"]["q_rmse_50"]) for r in rr]))),
        }
    m0 = [sw[(reg, "M0", 0.0, s)] for s in SEEDS]
    sel_v = {s: min(SLAMS, key=lambda l: sw[(reg, "M4", l, s)]["validation_mse"]) for s in SEEDS}
    sel_t = {s: min(SLAMS, key=lambda l: sw[(reg, "M4", l, s)]["splits"]["test"]["q_rmse_50"]) for s in SEEDS}
    cnt = lambda sel: {str(l): sum(v == l for v in sel.values()) for l in SLAMS}
    chosen = [sw[(reg, "M4", sel_v[s], s)] for s in SEEDS]
    selected += [(reg, s, sel_v[s]) for s in SEEDS]
    beats = {}
    for split in SPLITS:
        beats[split] = sum(sw[(reg, "M4", sel_v[s], s)]["splits"][split]["q_rmse_50"] < sw[(reg, "M0", 0.0, s)]["splits"][split]["q_rmse_50"] for s in SEEDS)
    allm = [r for lam in SLAMS for r in [sw[(reg, "M4", lam, s)] for s in SEEDS]]
    wrong_better = {}
    for split in SPLITS:
        wrong_better[split] = sum(
            r["x"] > WRONG and r["splits"][split]["q_rmse_50"] < sw[(reg, "M0", 0.0, r["seed"])]["splits"][split]["q_rmse_50"]
            for r in allm)
    partC[reg] = {
        "fixed_penalty": fixed,
        "m0_mean_stiffness_error": float(np.mean([r["x"] for r in m0])),
        "m0_geomean_q_rmse_50_test": float(np.exp(np.mean([np.log(r["splits"]["test"]["q_rmse_50"]) for r in m0]))),
        "selected_by_validation_counts": cnt(sel_v),
        "selected_by_test_counts_for_contrast": cnt(sel_t),
        "validation_selected_mean_stiffness_error": float(np.mean([r["x"] for r in chosen])),
        "validation_selected_stiffness_wrong_runs": sum(r["x"] > WRONG for r in chosen),
        "validation_selected_beats_m0_seeds_of_5": beats,
        "all_trained_runs_stiffness_wrong": sum(r["x"] > WRONG for r in allm),
        "all_trained_runs_total": len(allm),
        "all_trained_runs_wrong_and_beat_m0_by_split": wrong_better,
        "spearman_test_all_trained_runs": spearman([r["x"] for r in allm], [r["splits"]["test"]["q_rmse_50"] for r in allm]),
    }

# ---------------- Part D, scaled-up check on R1 and R2 (e2lab/ta_scaled_sweep.py, width 64, 720 updates, 1000 trajectories)
sc_dir = root / "results" / "ta_scaled_sweep"
sc_runs = json.loads((sc_dir / "all_runs.json").read_text())
sc_proto = json.loads((sc_dir / "PROTOCOL.json").read_text())
SC_SEEDS = sc_proto["protocol"]["seeds"]
SC_LAMS = sc_proto["protocol"]["lambdas"]
sc = {(r["regime"], r["variant"], r["lambda"], r["seed"]): r for r in sc_runs}
for r in sc_runs:
    r["x"] = abs(r["fitted_k"] - TANGENT[r["regime"]])
partD = {"protocol_sha256": sc_proto["sha256"], "n_runs": len(sc_runs), "seeds": SC_SEEDS, "lambdas": SC_LAMS,
         "setup": {k: sc_proto["protocol"][k] for k in ("iterations", "hidden", "n_train")}}
for reg in sc_proto["protocol"]["regimes"]:
    fixed = {}
    for lam in SC_LAMS:
        rr = [sc[(reg, "M4", lam, s)] for s in SC_SEEDS]
        fixed[str(lam)] = {
            "mean_validation_mse": float(np.mean([r["validation_mse"] for r in rr])),
            "mean_stiffness_error": float(np.mean([r["x"] for r in rr])),
            "geomean_q_rmse_50_test": float(np.exp(np.mean([np.log(r["splits"]["test"]["q_rmse_50"]) for r in rr]))),
        }
    sel_v = {s: min(SC_LAMS, key=lambda l: sc[(reg, "M4", l, s)]["validation_mse"]) for s in SC_SEEDS}
    chosen = [sc[(reg, "M4", sel_v[s], s)] for s in SC_SEEDS]
    allm = [sc[(reg, "M4", lam, s)] for lam in SC_LAMS for s in SC_SEEDS]
    partD[reg] = {
        "fixed_penalty": fixed,
        "selected_by_validation_counts": {str(l): sum(v == l for v in sel_v.values()) for l in SC_LAMS},
        "validation_selected_mean_stiffness_error": float(np.mean([r["x"] for r in chosen])),
        "validation_selected_stiffness_wrong_runs": sum(r["x"] > WRONG for r in chosen),
        "validation_selected_beats_m0_seeds_of_5": {
            split: sum(sc[(reg, "M4", sel_v[s], s)]["splits"][split]["q_rmse_50"] < sc[(reg, "M0", 0.0, s)]["splits"][split]["q_rmse_50"] for s in SC_SEEDS)
            for split in SPLITS},
        "all_trained_runs_stiffness_wrong": sum(r["x"] > WRONG for r in allm),
        "all_trained_runs_total": len(allm),
        "spearman_test_all_trained_runs": spearman([r["x"] for r in allm], [r["splits"]["test"]["q_rmse_50"] for r in allm]),
    }

# ---------------- figures
COL = {"M0": "#555555", "M2": "#c0392b", "M4": "#e67e22", "M5": "#1f77b4"}
MK = {"R0": "o", "R1": "s", "R2": "^", "R3": "D"}


def draw(ax, pts, title, xlabel=True, ring=None):
    for p in pts:
        ax.scatter(max(p["x"], 3e-4), p["y"], marker=MK[p["regime"]], s=26, alpha=0.8,
                   facecolors="none" if p["regime"] == "R3" else COL[p["model"]],
                   edgecolors=COL[p["model"]], linewidths=0.9)
        if p.get("sel"):
            ax.scatter(max(p["x"], 3e-4), p["y"], marker=MK[p["regime"]], s=95, facecolors="none",
                       edgecolors="black", linewidths=1.2)
    ax.axvline(WRONG, color="grey", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=9)
    if xlabel:
        ax.set_xlabel("stiffness error |k_fit - k_true|")
    ax.grid(alpha=0.25, lw=0.4)


selset = set(selected)


def sweep_pts(splits):
    out = []
    for r in sweep:
        for sp in splits:
            out.append({"x": r["x"], "y": r["splits"][sp]["q_rmse_50"], "regime": r["regime"],
                        "model": "M0" if r["variant"] == "M0" else ("M2" if r["lambda"] == 0 else "M4"),
                        "sel": r["variant"] == "M4" and (r["regime"], r["seed"], r["lambda"]) in selset})
    return out


p22_pts = [{"x": j["x"], "y": j["y"], "regime": j["regime"], "model": j["method"]} for j in p22]
out = root / "figures" / "phase22"
out.mkdir(parents=True, exist_ok=True)
handles = [plt.Line2D([], [], marker="o", ls="", color=COL[m], label=l) for m, l in
           (("M0", "M0"), ("M2", "M2 (penalty 0)"), ("M4", "M4"), ("M5", "M5"))]
handles += [plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="black", markersize=9,
                       label="chosen on validation")]
handles += [plt.Line2D([], [], marker=MK[r], ls="", color="black", fillstyle="none" if r == "R3" else "full", label=r)
            for r in ("R0", "R1", "R2", "R3")]

fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9))
draw(axs[0], sweep_pts(["test"]), "(a) five fresh seeds, test")
draw(axs[1], sweep_pts(["ood_energy", "ood_size", "ood_topology"]), "(b) same, three OOD splits")
draw(axs[2], p22_pts, "(c) ten data draws, test")
axs[0].set_ylabel("position RMSE at step 50")
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.legend(handles=handles, fontsize=6.5, ncol=9, loc="lower center", frameon=False, handletextpad=0.2, columnspacing=1.0)
fig.savefig(out / "fig7_stiffness_error_vs_forecast_error.png", dpi=200)
plt.close(fig)

result = {
    "id": "TA_FEEDBACK_ANALYSIS_2026-12-10",
    "status": "exploratory, added after TA feedback. Parts A and B reuse saved results. Part C reads fresh models trained by e2lab.ta_validation_sweep. Part D reads a scaled-up check on R1 and R2 trained by e2lab.ta_scaled_sweep. No confirmatory claim",
    "definitions": {
        "stiffness_error": "abs(fitted k - generating tangent stiffness at origin), 1.0 in R0 to R2, 1.3 in R3",
        "forecast_error": "open-loop position RMSE at step 50",
        "physics_wrong": "stiffness error above %s" % WRONG,
        "validation_selection": "lowest best_validation among M2 and M4 at 0.01, 0.1, 1 for one (draw, regime, k_init), test read afterwards",
    },
    "part_a_original_checkpoints": partA,
    "part_a_phase22_base_jobs": partA_p22,
    "part_b_validation_selected_penalty": partB,
    "part_c_fresh_seed_validation_sweep": partC,
    "part_d_scaled_check_r1_r2": partD,
}
dest = root / "runs" / "phase22" / "analysis" / "TA_FEEDBACK_ANALYSIS.json"
text = json.dumps(result, indent=1, sort_keys=True)
dest.write_text(text)
dest.with_suffix(".sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "  TA_FEEDBACK_ANALYSIS.json\n")
print(text)
