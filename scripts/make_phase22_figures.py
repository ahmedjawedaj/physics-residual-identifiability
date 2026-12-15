"""Figures for the Phase 22 report. Reads ANALYSIS.json and ANALYSIS_EXT.json only."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
an = root / "runs" / "phase22" / "analysis"
base = json.loads((an / "ANALYSIS.json").read_text())
ext = json.loads((an / "ANALYSIS_EXT.json").read_text())
out = root / "figures" / "phase22"
out.mkdir(parents=True, exist_ok=True)
KI = [0.3, 0.7, 1.0, 1.5]
COL = {"M2": "#c0392b", "M4": "#e67e22", "M5": "#1f77b4"}

fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, reg in zip(axs[:2], ("R1", "R2")):
    for m in ("M2", "M4", "M5"):
        d = base["FB_init_dependence"]["detail"][f"{m}|{reg}"]["mean_fitted_k_by_k_init"]
        ax.plot(KI, [d[str(k)] for k in KI], "o-", color=COL[m], label=f"{m}")
    ax.plot(KI, KI, ":", color="grey", label="fitted k = k_init (gauge line)")
    ax.axhline(1.0, color="black", lw=0.8)
    ax.set_title(f"{reg}: 180 iterations, base k learning rate")
    ax.set_xlabel("k_init")
ax = axs[2]
for m in ("M2", "M5"):
    for reg, ls in (("R1", "-"), ("R2", "--")):
        d = ext["K_tuned_gauge_check"]["detail"][f"{reg}|{m}"]["mean_fitted_k_by_k_init"]
        ax.plot(KI, [d[str(k)] for k in KI], "o" + ls, color=COL[m], label=f"{m} {reg}")
ax.plot(KI, KI, ":", color="grey")
ax.axhline(1.0, color="black", lw=0.8)
ax.set_title("Tuned: k lr x10, 180 it (exploratory)")
ax.set_xlabel("k_init")
axs[0].set_ylabel("mean fitted k over 10 draws (truth 1.0)")
axs[0].legend(fontsize=8)
axs[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "fig1_fitted_k_vs_k_init.png", dpi=140)
plt.close(fig)

G = ext["G_m5_optimisation"]["table"]
labels = ["180it x1", "720it x1", "180it x10", "720it x10"]
keys = ["180it|k_lr_x1", "720it|k_lr_x1", "180it|k_lr_x10", "720it|k_lr_x10"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, reg in zip(axs, ("R1", "R2")):
    for m in ("M2", "M5"):
        vals = []
        for k in keys:
            kk = f"{reg}|{m}|{k}" if not k.startswith("180it|k_lr_x1") or k.endswith("x10") else f"{reg}|{m}|180it|k_lr_x1"
            vals.append(G[kk]["mean_rmse50"])
        ax.plot(labels, vals, "o-", color=COL[m], label=m)
    ax.set_yscale("log")
    ax.set_title(f"{reg}: position RMSE at step 50 (test)")
    ax.tick_params(axis="x", rotation=20)
axs[0].set_ylabel("mean RMSE over 10 draws")
axs[0].legend()
fig.tight_layout()
fig.savefig(out / "fig2_m5_optimisation.png", dpi=140)
plt.close(fig)

T = base["FC_data_efficiency"]["table_exploratory"]
H = ext["H_tiny_data"]["table"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, reg in zip(axs, ("R1", "R2")):
    for m, c in (("M0", "#555"), ("M1", "#2ca02c"), ("M2", COL["M2"]), ("M5", COL["M5"])):
        xs, ys = [], []
        for n in (2, 5):
            xs.append(n); ys.append(H[f"{reg}|{m}|n={n}"]["mean_rmse50"])
        for n in (10, 20, 40, 80, 200):
            xs.append(n); ys.append(T[f"{reg}|{m}|{n}"]["mean_rmse50"])
        ax.plot(xs, ys, "o-", color=c, label=m)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"{reg}: RMSE at step 50 vs training trajectories")
    ax.set_xlabel("n_train")
axs[0].set_ylabel("mean RMSE")
axs[0].legend()
fig.tight_layout()
fig.savefig(out / "fig3_data_efficiency.png", dpi=140)
plt.close(fig)

N = ext["N_noise"]["table"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, reg in zip(axs, ("R1", "R2")):
    for m, c in (("M0", "#555"), ("M1", "#2ca02c"), ("M2", COL["M2"]), ("M5", COL["M5"])):
        sg = [0.0, 0.003, 0.01, 0.03]
        ys = [N[f"{reg}|{m}|n=200|sigma={'0' if s == 0 else format(s, 'g')}"]["mean_rmse50"] for s in sg]
        ax.plot([max(s, 0.001) for s in sg], ys, "o-", color=c, label=m)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"{reg}: RMSE vs observation noise (n=200)")
    ax.set_xlabel("sigma (0 plotted at 0.001)")
axs[0].set_ylabel("mean RMSE")
axs[0].legend()
fig.tight_layout()
fig.savefig(out / "fig4_noise.png", dpi=140)
plt.close(fig)

L = ext["L_multiplier_dose_response"]["table"]
MULTS = [1, 3, 10, 30, 100]
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, reg in zip(axs, ("R1", "R2")):
    for m in ("M2", "M5"):
        ax.plot(MULTS, [L[f"{reg}|{m}|x{x}"]["mean_slope_fitted_k_on_k_init"] for x in MULTS], "o-", color=COL[m], label=m)
    ax.set_xscale("log")
    ax.set_title(f"{reg}: slope of fitted k on k_init")
    ax.set_xlabel("k learning rate multiplier (exploratory)")
axs[0].set_ylabel("slope (0 means fitted k ignores the start)")
axs[0].legend()
fig.tight_layout()
fig.savefig(out / "fig5_dose_response.png", dpi=140)
plt.close(fig)

F = ext["F_fresh_seeds"]["per_seed"]
SEEDS = [44, 55, 66, 77, 88]
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, reg in zip(axs, ("R1", "R2")):
    for lr, mk in (("0.012", "o"), ("0.024", "s")):
        ys = [F[f"{reg}|lr={lr}|x10|test|seed={sd}"]["mean_log_ratio_M5_over_M2"] for sd in SEEDS]
        ax.plot(range(len(SEEDS)), ys, mk, color=COL["M5"], label=f"lr {lr}")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(SEEDS)))
    ax.set_xticklabels([str(sd) for sd in SEEDS])
    ax.set_title(f"{reg}: M5 minus M2 log RMSE, test, per fresh seed")
    ax.set_xlabel("optimiser seed (below zero means M5 lower)")
axs[0].set_ylabel("mean over 10 draws")
axs[0].legend()
fig.tight_layout()
fig.savefig(out / "fig6_fresh_seeds.png", dpi=140)
plt.close(fig)
print(sorted(p.name for p in out.glob("*.png")))
