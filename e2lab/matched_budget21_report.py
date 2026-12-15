"""Phase 21 report and figures, generated only from ANALYSIS.json and the per-run records."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import matched_budget21 as mb
from . import matched_budget21_analysis as an

METHODS = mb.METHODS
COL = {"M0": "#7f7f7f", "M1": "#8c564b", "M2": "#1f77b4", "M3": "#2ca02c", "M4": "#d62728", "P25": "#9467bd"}


def f(x, n=5):
    return "n/a" if x is None else (f"{x:.{n}f}" if abs(x) >= 1e-3 or x == 0 else f"{x:.2e}")


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fig_primary(a, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, metric, title in ((axes[0], "position_rmse_step50_test", "Position RMSE at step 50 (test)"),
                              (axes[1], "abs_fitted_k_error_vs_1", "Absolute error of fitted k against 1.0")):
        rows = [r for r in a["primary_core_seeds"] if r["metric"] == metric]
        for i, r in enumerate(rows):
            d = np.asarray(r["per_draw_difference"]) / r["mean_second"]
            y = np.full(len(d), i) + np.linspace(-0.15, 0.15, len(d))
            ax.scatter(d, y, s=14, color="#444", alpha=0.7)
            ax.scatter([d.mean()], [i], marker="D", s=60, color="#d62728" if r["reject_at_0.05"] else "#999", zorder=3)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{r['regime']} {r['first']} minus {r['second']}  (Holm p {r['p_holm']:.3f})" for r in rows], fontsize=8)
        ax.set_xlabel("per-draw diff / mean of second (negative: first better)", fontsize=9)
        ax.set_title(title)
        ax.invert_yaxis()
    fig.suptitle("Primary family: 10 data draws, seeds 11, 22, 33. Red diamond: rejected at 0.05 after Holm", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_kvr(st, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
    for ax, regime in zip(axes, an.PRIMARY_REGIMES):
        for m in an.K_METHODS:
            xs, ys = [], []
            for d in mb.DRAWS:
                for s in an.CORE:
                    r = st.rec(st.final(d, regime, m, s))
                    xs.append(an.kerr(r)); ys.append(an.rmse(r))
            ax.scatter(xs, ys, s=16, alpha=0.7, color=COL[m], label=m)
        ax.set_yscale("log")
        ax.set_xlabel("|fitted k - 1.0|")
        ax.set_ylabel("test position RMSE at step 50")
        ax.set_title(regime)
        ax.legend()
    fig.suptitle("Fitted k against forecast accuracy, one point per (draw, seed)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_cal(a, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, regime in zip(axes, an.PRIMARY_REGIMES):
        for m in an.K_METHODS:
            c = a["calibration"][f"{regime}|{m}"]
            ax.plot(c["levels"], np.asarray(c["coverage_by_step_and_level"])[1], marker="o", color=COL[m], label=m)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("nominal central interval level")
        ax.set_ylabel("empirical coverage")
        ax.set_title(f"{regime}, step 50, 5-member ensemble")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_iter(a, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, regime in zip(axes, an.PRIMARY_REGIMES):
        for m in mb.ABLATION_METHODS:
            xs = [90, 180, 360, 720]
            ys = [a["ablations"][f"{regime}|{m}|iterations=90"]["rmse50_mean"], a["ablations"][f"{regime}|{m}|base"]["rmse50_mean"],
                  a["ablations"][f"{regime}|{m}|iterations=360"]["rmse50_mean"], a["ablations"][f"{regime}|{m}|iterations=720"]["rmse50_mean"]]
            ax.plot(xs, ys, marker="o", color=COL[m], label=m)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("training iterations (common budget is 180)")
        ax.set_ylabel("test position RMSE at step 50")
        ax.set_title(f"{regime}, 5 draws, seed 11, default penalty")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_stress(a, path):
    names = ["init_noise_0.01", "init_noise_0.03", "velocity_from_positions", "heterogeneous_mass", "long_horizon_600"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, regime in zip(axes, an.PRIMARY_REGIMES):
        w = 0.13
        for i, m in enumerate(METHODS):
            v = [a["stress"][f"{regime}|{m}|{n}"]["ratio_to_test_step200_median_over_draws"] for n in names]
            ax.bar(np.arange(len(names)) + (i - 2.5) * w, v, w, color=COL[m], label=m)
        ax.set_yscale("log")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7)
        ax.set_ylabel("stressed RMSE / test RMSE at step 200 (median over draws)")
        ax.set_title(regime)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def build(root):
    root = Path(root)
    ap = mb.phase_root(root) / "analysis"
    a = json.loads((ap / "ANALYSIS.json").read_text())
    st = an.Store(root)
    figs = ap / "figures"
    figs.mkdir(exist_ok=True)
    fig_primary(a, figs / "fig1_primary_tests.png")
    fig_kvr(st, figs / "fig2_fitted_k_vs_rmse.png")
    fig_cal(a, figs / "fig3_calibration_step50.png")
    fig_iter(a, figs / "fig4_iterations_ablation.png")
    fig_stress(a, figs / "fig5_inference_stress.png")
    T = a["tables_tuned_arm_R1_R2"]
    L = []
    L.append("# Phase 21: matched-budget comparison of M0 to M4 and the 2025 projection port\n")
    L.append("Scope: ten locally generated synthetic data draws from one six-node spring-graph mechanism, regimes R1 and R2 for the primary family, "
             "R0 and R3 as default-hyperparameter controls. Not external data, not a physical measurement, not independently reproduced. "
             "The protocol, the amendment A1 and the evaluation definitions were frozen and hashed before the data they govern were read. "
             "Every number below is computed by `e2lab/matched_budget21_analysis.py` from the per-run records.\n")
    L.append("## 1. Primary family (14 tests, Holm)\n")
    L.append("Unit: data draw (10). Value per draw: mean over optimizer seeds 11, 22 and 33 of the tuned arm. A negative difference means the first method has the lower error. "
             "Amendment A2 (written in the analysis protocol) replaced the frozen five-seed mean with the three seeds every method has, because M0 only has three.\n")
    rows = []
    for r in a["primary_core_seeds"]:
        rows.append([r["metric"].replace("_", " "), r["regime"], f"{r['first']} minus {r['second']}", f(r["mean_first"]), f(r["mean_second"]), f(r["mean_difference"]),
                     f"{r['first_lower_in_draws']}/{r['of_draws']}", f"{r['p_raw']:.4f}", f"{r['p_holm']:.4f}", "yes" if r["reject_at_0.05"] else "no"])
    L.append(md_table(["metric", "regime", "comparison", "first", "second", "mean diff", "first lower", "p raw", "p Holm", "reject"], rows))
    sens = a["primary_sensitivity_all_seeds"]
    flips = [(i, c["reject_at_0.05"], s["reject_at_0.05"]) for i, (c, s) in enumerate(zip(a["primary_core_seeds"], sens))]
    changed = [a["primary_core_seeds"][i] for i, c, s in flips if c != s]
    L.append(f"\nFigure 1 shows the per-draw differences. Rejections: {sum(r['reject_at_0.05'] for r in a['primary_core_seeds'])} of 14 with seeds 11, 22, 33 "
             f"and {sum(r['reject_at_0.05'] for r in sens)} of 14 with every available seed (sensitivity). "
             + ("Tests whose decision differs between the two: " + ", ".join(f"{r['regime']} {r['metric'].replace('_',' ')} {r['first']} minus {r['second']}" for r in changed) + "." if changed else "No decision changes between the two.")
             + " With ten draws the smallest possible exact p is 0.00195, so Holm over 14 tests can at best reach 0.0273.\n")
    L.append("![primary tests](figures/fig1_primary_tests.png)\n")
    L.append("### Reading of the primary results\n")
    def get(metric, regime, a_, b_):
        return next(r for r in a["primary_core_seeds"] if r["metric"] == metric and r["regime"] == regime and r["first"] == a_ and r["second"] == b_)
    for regime in an.PRIMARY_REGIMES:
        m42 = get("position_rmse_step50_test", regime, "M4", "M2")
        p42 = get("position_rmse_step50_test", regime, "P25", "M4")
        k42 = get("abs_fitted_k_error_vs_1", regime, "M4", "M2")
        kp4 = get("abs_fitted_k_error_vs_1", regime, "P25", "M4")
        L.append(f"- {regime}: M4 minus M2 forecast difference {f(m42['mean_difference'])} (M2 lower in {10 - m42['first_lower_in_draws']} of 10 draws, Holm p {m42['p_holm']:.3f}). "
                 f"P25 minus M4 forecast difference {f(p42['mean_difference'])} (Holm p {p42['p_holm']:.3f}). "
                 f"Fitted-k error M4 minus M2 {f(k42['mean_difference'])} (Holm p {k42['p_holm']:.3f}), P25 minus M4 {f(kp4['mean_difference'])} (Holm p {kp4['p_holm']:.3f}).")
    L.append("")
    L.append("## 2. Forecast error tables (tuned arm, R1 and R2, mean over 10 draws of the per-draw seed mean)\n")
    for split in ["test"] + an.OOD:
        rows = []
        for regime in an.PRIMARY_REGIMES:
            for m in METHODS:
                rows.append([regime, m] + [f(T[f"{regime}|{m}|{split}|{h}"]["mean"]) for h in ("10", "50", "100", "200")] + [f(T[f"{regime}|{m}|{split}|failure"]["mean"], 3)])
        L.append(f"**{split}** (position RMSE at step 10, 50, 100, 200, and the share of trajectories above 0.10 at step 200)\n")
        L.append(md_table(["regime", "method", "h10", "h50", "h100", "h200", "failure rate"], rows) + "\n")
    L.append("## 3. Identification (exploratory)\n")
    L.append("`k_eff` and `c_eff` are the total stiffness and damping slopes of the whole edge force near zero. They are identifiable even when the split between the known term k and the learned residual is not. "
             "True k_eff is k plus delta_k and true c_eff is c. Fitted k is the model's own known-term coefficient. Spearman is across the 30 (draw, seed) runs.\n")
    rows = []
    for key, v in a["identification"].items():
        rg, m = key.split("|")
        rows.append([rg, m, f(v["true_k_eff"], 3), f(v["k_eff_mean"], 4), f(v["k_eff_abs_error_mean"], 4), f(v["true_c_eff"], 3), f(v["c_eff_mean"], 4),
                     f(v.get("fitted_k_mean"), 3) if "fitted_k_mean" in v else "none", f(v.get("abs_fitted_k_error_mean"), 3) if "fitted_k_mean" in v else "none",
                     f(v.get("spearman_abs_k_error_vs_rmse50"), 2) if "fitted_k_mean" in v else "none"])
    L.append(md_table(["regime", "method", "true k_eff", "k_eff", "abs err", "true c_eff", "c_eff", "fitted k", "abs err vs 1.0", "Spearman k err vs RMSE"], rows) + "\n")
    L.append("![fitted k vs rmse](figures/fig2_fitted_k_vs_rmse.png)\n")
    L.append("## 4. Inference-time stress (exploratory)\n")
    L.append("RMSE at step 200 (step 600 for the long horizon) and the ratio to the same model's undisturbed test RMSE at step 200, median over draws.\n")
    rows = []
    for key, v in a["stress"].items():
        rg, m, n = key.split("|")
        rows.append([rg, m, n, v["horizon"], f(v["rmse_mean"]), f(v["failure_rate_mean"], 3), f(v["ratio_to_test_step200_median_over_draws"], 1)])
    L.append(md_table(["regime", "method", "stress", "step", "RMSE", "failure rate", "ratio"], rows) + "\n")
    L.append("The ratio is relative to each model's own undisturbed error, so a model with a poor baseline (M0) looks robust here. Read the RMSE column for absolute levels.\n")
    L.append("![stress](figures/fig5_inference_stress.png)\n")
    L.append("## 5. Tuned against default hyperparameters, and the oracle gap (exploratory)\n")
    rows = []
    for key, v in a["default_vs_tuned"].items():
        if "tuned_mean" in v:
            rows.append([key.replace("|", " "), f(v["tuned_mean"]), f(v["default_mean"]), f(v["mean_difference_tuned_minus_default"]), f"{v['tuned_lower_in_draws']}/10", f"{v['p_signflip_exploratory']:.4f}"])
    L.append(md_table(["regime method", "tuned", "default", "tuned minus default", "tuned lower", "p (uncorrected)"], rows) + "\n")
    rows = []
    for key, v in a["default_vs_tuned"].items():
        if "default_minus_O2" in key:
            rows.append([key.replace("|", " ").replace("_default_minus_O2", ""), f(v["mean_difference"]), f"{v['method_lower_in_draws']}/10", f"{v['p_signflip_exploratory']:.4f}"])
    o2 = {r: a["default_vs_tuned"][f"{r}|O2_oracle_default"]["rmse50_mean"] for r in an.PRIMARY_REGIMES}
    L.append(f"O2 fixes k at the true 1.0 (non-deployable). Default-arm O2 RMSE at step 50: R1 {f(o2['R1'])}, R2 {f(o2['R2'])}. Difference of each method (default hyperparameters) minus O2:\n")
    L.append(md_table(["regime method", "mean diff", "method lower", "p (uncorrected)"], rows) + "\n")
    L.append("## 6. Ablations (exploratory, 5 draws, seed 11)\n")
    L.append("Base is hidden 16, 180 iterations, horizon 5 with the default penalty. Differences are paired by draw.\n")
    rows = []
    for key, v in a["ablations"].items():
        rg, m, var = key.split("|")
        if var == "base":
            rows.append([rg, m, "base", f(v["rmse50_mean"]), f(v["abs_k_error_mean"], 3), "", ""])
        else:
            rows.append([rg, m, var, f(v["rmse50_mean"]), f(v["abs_k_error_mean"], 3), f(v["rmse_diff_vs_base"]), f"{v['lower_than_base_in_draws']}/{v['of_draws']}"])
    L.append(md_table(["regime", "method", "variant", "RMSE50", "abs k err", "RMSE diff vs base", "lower than base"], rows) + "\n")
    r720 = a["ablations"]["R2|M4|iterations=720"]
    rb = a["ablations"]["R2|M4|base"]
    L.append(f"Budget sensitivity: for M4 in R2, 720 iterations give RMSE50 {f(r720['rmse50_mean'])} and fitted-k error {f(r720['abs_k_error_mean'], 3)}, against {f(rb['rmse50_mean'])} and {f(rb['abs_k_error_mean'], 3)} at the common 180. "
             "The primary conclusions therefore hold at the common 180-iteration budget and should not be read as statements about converged models.\n")
    L.append("![iterations](figures/fig4_iterations_ablation.png)\n")
    L.append("## 7. Ensemble calibration (exploratory, M2, M4 and P25, five members per draw)\n")
    rows = []
    for key, v in a["calibration"].items():
        rg, m = key.split("|")
        for i, s in enumerate(v["steps"]):
            rows.append([rg, m, s, f(v["coverage_at_nominal_90_by_step_mean"][i], 3), f(v["ece_by_step_mean"][i], 3), f(v["crps_by_step_mean"][i]), f(v["conformal_coverage_by_step_mean"][i], 3),
                         f(v["conformal_interval_width_by_step"][i]), f(v["naive_gaussian90_width_by_step"][i])])
    L.append(md_table(["regime", "method", "step", "coverage at nominal 90", "ECE", "CRPS", "conformal coverage", "conformal width", "Gaussian 90 width"], rows) + "\n")
    L.append("![calibration](figures/fig3_calibration_step50.png)\n")
    L.append("## 8. Failure detection (exploratory)\n")
    L.append("The frozen label is an ensemble-mean position RMSE above 0.10 at step 200. On the test split no trajectory meets it, so AUROC is undefined there. "
             "The same detector was scored on the OOD splits, where failures exist only in R2 ood_energy.\n")
    rows = []
    for key, v in a["failure_detection_ood_exploratory"].items():
        rg, m, sp = key.split("|")
        rows.append([rg, m, sp, f(v["failure_prevalence_mean"], 3), v["pooled_failures"], f(v["auroc_step200_std_pooled"], 3), f(v["auroc_step50_std_pooled"], 3)])
    L.append(md_table(["regime", "method", "split", "failure prevalence", "failures of 400", "AUROC std step 200", "AUROC std step 50"], rows) + "\n")
    L.append("## 9. R0 and R3 controls (default hyperparameters, seed 11, exploratory)\n")
    rows = [[k.replace("|", " "), f(v["rmse50_mean"]), f(v["rmse50_sd"]), f(v["abs_k_error_mean"], 3), f(v["k_eff_mean"], 4), f(v["c_eff_mean"], 4)] for k, v in a["controls_R0_R3_default_arm"].items()]
    L.append(md_table(["regime method", "RMSE50 mean", "sd over draws", "abs fitted k err", "k_eff", "c_eff"], rows) + "\n")
    L.append("R3 has an exact decomposition ambiguity by construction, so a fitted k near 1.0 or near 1.3 is not evidence of correct recovery there. k_eff is the quantity to read.\n")
    L.append("## 10. Run accounting and limits\n")
    L.append(f"- Training jobs: tune 480, final 480, default 400, ablation 270 unique jobs. Failed or non-finite jobs: {len(a['failed_jobs'])}.")
    L.append("- Amendment A1 cut the tuning regimes to R1 and R2 and reduced default and ablation arms. The unused R0 and R3 tuning jobs are not selected from.")
    L.append("- Amendment A2 (analysis protocol) uses seeds 11, 22, 33 for the primary unit. The five-seed version is in the sensitivity block of `ANALYSIS.json`.")
    L.append("- Ten draws give a smallest exact two-sided p of 0.00195. Intervals and every quantity outside the primary family are exploratory.")
    L.append("- One mechanism family, scalar-coordinate graph, local generator. No claim about real systems.")
    (ap / "PHASE21_REPORT.md").write_text("\n".join(L) + "\n")
    h = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ap.glob("*")) if p.is_file() and p.name != "SHA256SUMS.json"}  # a file cannot list its own hash
    h.update({f"figures/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(figs.glob("*.png"))})
    (ap / "SHA256SUMS.json").write_text(json.dumps(h, indent=1))
    return {"report": str(ap / "PHASE21_REPORT.md"), "figures": len(list(figs.glob('*.png')))}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    print(json.dumps(build(p.parse_args().root)))
