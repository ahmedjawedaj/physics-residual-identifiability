"""Phase 21 analysis. Runs after every evaluation record exists.

Primary family (frozen before any data): 14 exact sign-flip tests on 10 paired data-draw differences with Holm correction.
Everything else is exploratory and labelled so. All numbers in the report come from this module's output, not from prose.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata

from . import matched_budget21 as mb
from .matched_budget21_eval import read_set, SAVE_STEPS, plan_items
from .physics import REGIMES

CORE = [11, 22, 33]
ALL5 = [11, 22, 33, 44, 55]
PRIMARY_REGIMES = ["R1", "R2"]
OOD = ["ood_energy", "ood_size", "ood_topology"]
K_METHODS = ["M2", "M4", "P25"]
FAIL_T = 0.10

ANALYSIS_PROTOCOL = {
    "id": "MATCHED_BUDGET21_ANALYSIS_V1",
    "written": "2026-12-08, after all training and after 'eval_groups_left' reached zero or while evaluation was still running, "
               "before any aggregate of test, OOD or stress results was computed. One M0 R2 draw 301000 eval record was opened earlier "
               "only to read its field names",
    "deviation_A2": "The frozen primary unit says mean over 5 optimizer seeds. Amendment A1 gave M0 only seeds 11, 22 and 33. "
                    "The primary analysis therefore uses seeds 11, 22 and 33, which every method has. "
                    "A sensitivity analysis uses every available seed (5 for M2, M4 and P25, 3 for M0) and is reported separately.",
    "primary_family": "14 tests, exact two-sided sign-flip on 10 paired draw differences, Holm over 14",
    "primary_tests": {"position_rmse_step50_test": ["M4-M2", "P25-M2", "P25-M4", "M2-M0"],
                      "abs_fitted_k_error_vs_1": ["M4-M2", "P25-M2", "P25-M4"], "regimes": PRIMARY_REGIMES},
    "difference_sign": "first minus second, so a negative difference means the first method has lower error",
    "calibration": {"members": ALL5, "methods": K_METHODS, "steps": list(SAVE_STEPS), "levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                    "conformal": "per step, scale c is the 0.90 quantile of |y-mean|/std over all val coordinates of the same draw, applied to test",
                    "crps": "Gaussian closed form with ensemble mean and sample std (ddof 1), std floor 1e-8"},
    "failure_detection": {"label": "ensemble-mean position RMSE at step 200 above 0.10 on test trajectories",
                          "scores": ["ensemble std at step 200 (mean over coordinates)", "ensemble std at step 50"], "statistic": "AUROC, Mann-Whitney form"},
    "exploratory": "everything except the primary family",
}


# ---------- statistics ----------
def signflip_p(d):
    d = np.asarray(d, float)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    means = np.abs((signs * d).mean(axis=1))
    obs = abs(d.mean())
    return float(np.mean(means >= obs - 1e-12 * max(1.0, obs)))


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def boot_ci(d, n=20000, seed=659):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


# ---------- loading ----------
class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.pr = mb.phase_root(root)
        self.cache = {}

    def jd(self, s):
        return self.pr / "models" / str(s["draw"]) / mb.jid(s)

    def rec(self, s):
        j = mb.jid(s)
        if j not in self.cache:
            jd = self.jd(s)
            if not (jd / "eval.json").exists() or not (jd / "done.json").exists():
                self.cache[j] = None
            else:
                self.cache[j] = (json.loads((jd / "eval.json").read_text()), json.loads((jd / "done.json").read_text()))
        return self.cache[j]

    def final(self, draw, regime, method, seed):
        sel = mb.load_selection(self.root)["selected"][f"{draw}|{regime}|{method}"]
        return mb.spec(draw, regime, method, seed, **sel["hp_override"])

    def default(self, draw, regime, method, seed):
        return mb.spec(draw, regime, method, seed, **mb.default_hp(method))


def rmse(rec, split="test", h="50"):
    return rec[0]["sets"][split]["pos_rmse"][h]


def kerr(rec):
    return abs(rec[1]["fitted_k"] - 1.0)


def unit(vals):
    return float(np.mean(vals))


def collect(st, regime, method, seeds, fn, kind="final"):
    out = []
    for d in mb.DRAWS:
        vs = []
        for s in seeds:
            sp = st.final(d, regime, method, s) if kind == "final" else st.default(d, regime, method, s)
            r = st.rec(sp)
            if r is None:
                raise RuntimeError(f"missing record {kind} {d} {regime} {method} {s}")
            vs.append(fn(r))
        out.append(unit(vs))
    return out


# ---------- primary family ----------
def primary(st, seeds_for):
    rows = []
    for regime in PRIMARY_REGIMES:
        for (a, b) in [("M4", "M2"), ("P25", "M2"), ("P25", "M4"), ("M2", "M0")]:
            rows.append(("position_rmse_step50_test", regime, a, b, rmse))
        for (a, b) in [("M4", "M2"), ("P25", "M2"), ("P25", "M4")]:
            rows.append(("abs_fitted_k_error_vs_1", regime, a, b, kerr))
    res = []
    for metric, regime, a, b, fn in rows:
        va = collect(st, regime, a, seeds_for(a), fn)
        vb = collect(st, regime, b, seeds_for(b), fn)
        d = np.asarray(va) - np.asarray(vb)
        res.append({"metric": metric, "regime": regime, "first": a, "second": b, "mean_first": float(np.mean(va)), "mean_second": float(np.mean(vb)),
                    "mean_difference": float(d.mean()), "relative_difference": float(d.mean() / np.mean(vb)) if np.mean(vb) else None,
                    "first_lower_in_draws": int((d < 0).sum()), "of_draws": len(d), "p_raw": signflip_p(d),
                    "bootstrap95_exploratory": boot_ci(d), "per_draw_difference": d.tolist()})
    adj = holm([r["p_raw"] for r in res])
    for r, p in zip(res, adj):
        r["p_holm"] = p
        r["reject_at_0.05"] = bool(p < 0.05)
    return res


# ---------- descriptive tables ----------
def tables(st):
    out = {}
    for regime in PRIMARY_REGIMES:
        for m in mb.METHODS:
            for split in ["test"] + OOD:
                for h in ["10", "50", "100", "200"]:
                    v = collect(st, regime, m, CORE, lambda r: rmse(r, split, h))
                    out[f"{regime}|{m}|{split}|{h}"] = {"mean": float(np.mean(v)), "sd_over_draws": float(np.std(v, ddof=1)), "median": float(np.median(v))}
                f = collect(st, regime, m, CORE, lambda r: r[0]["sets"][split]["failure_rate"])
                out[f"{regime}|{m}|{split}|failure"] = {"mean": float(np.mean(f))}
    return out


def controls(st):
    out = {}
    for regime in ["R0", "R3"]:
        for m in mb.METHODS:
            v = [rmse(st.rec(st.default(d, regime, m, mb.TUNE_SEED))) for d in mb.DRAWS]
            ks = [abs(st.rec(st.default(d, regime, m, mb.TUNE_SEED))[1]["fitted_k"] - 1.0) for d in mb.DRAWS] if m in K_METHODS else None
            ide = [st.rec(st.default(d, regime, m, mb.TUNE_SEED))[0]["identification"] for d in mb.DRAWS]
            out[f"{regime}|{m}"] = {"arm": "default hyperparameters, seed 11, exploratory control", "rmse50_mean": float(np.mean(v)),
                                    "rmse50_sd": float(np.std(v, ddof=1)), "abs_k_error_mean": float(np.mean(ks)) if ks else None,
                                    "k_eff_mean": float(np.mean([i["k_eff"] for i in ide])), "c_eff_mean": float(np.mean([i["c_eff"] for i in ide]))}
    return out


def identification(st):
    out = {}
    for regime in PRIMARY_REGIMES:
        p = REGIMES[regime]
        kt, ct = p["k"] + p["delta_k"], p["c"]
        for m in mb.METHODS:
            ke, ce, fk, rm = [], [], [], []
            for d in mb.DRAWS:
                for s in CORE:
                    r = st.rec(st.final(d, regime, m, s))
                    ke.append(r[0]["identification"]["k_eff"]); ce.append(r[0]["identification"]["c_eff"])
                    rm.append(rmse(r))
                    if m in K_METHODS:
                        fk.append(r[1]["fitted_k"])
            rec = {"true_k_eff": kt, "true_c_eff": ct, "k_eff_mean": float(np.mean(ke)), "k_eff_sd": float(np.std(ke, ddof=1)),
                   "k_eff_abs_error_mean": float(np.mean(np.abs(np.asarray(ke) - kt))),
                   "c_eff_mean": float(np.mean(ce)), "c_eff_abs_error_mean": float(np.mean(np.abs(np.asarray(ce) - ct)))}
            if fk:
                fk = np.asarray(fk)
                rec.update({"fitted_k_mean": float(fk.mean()), "fitted_k_sd": float(fk.std(ddof=1)), "abs_fitted_k_error_mean": float(np.abs(fk - 1).mean()),
                            "spearman_abs_k_error_vs_rmse50": spearman(np.abs(fk - 1), rm), "n_runs": len(fk)})
            out[f"{regime}|{m}"] = rec
    return out


def stress(st):
    out = {}
    names = ["init_noise_0.01", "init_noise_0.03", "velocity_from_positions", "heterogeneous_mass", "long_horizon_600"]
    for regime in PRIMARY_REGIMES:
        for m in mb.METHODS:
            base = collect(st, regime, m, CORE, lambda r: rmse(r, "test", "200"))
            for n in names:
                h = "600" if n == "long_horizon_600" else "200"
                v = collect(st, regime, m, CORE, lambda r: r[0]["sets"][n]["pos_rmse"][h])
                f = collect(st, regime, m, CORE, lambda r: r[0]["sets"][n]["failure_rate"])
                out[f"{regime}|{m}|{n}"] = {"horizon": int(h), "rmse_mean": float(np.mean(v)), "failure_rate_mean": float(np.mean(f)),
                                            "ratio_to_test_step200_median_over_draws": float(np.median(np.asarray(v) / np.asarray(base)))}
    return out


def default_vs_tuned(st):
    out = {}
    for regime in PRIMARY_REGIMES:
        for m in mb.METHODS:
            t = collect(st, regime, m, mb.A1_DEFAULT_SEEDS_MAIN, rmse)
            dflt = collect(st, regime, m, mb.A1_DEFAULT_SEEDS_MAIN, rmse, kind="default")
            d = np.asarray(t) - np.asarray(dflt)
            out[f"{regime}|{m}"] = {"tuned_mean": float(np.mean(t)), "default_mean": float(np.mean(dflt)), "mean_difference_tuned_minus_default": float(d.mean()),
                                    "tuned_lower_in_draws": int((d < 0).sum()), "p_signflip_exploratory": signflip_p(d), "seeds": mb.A1_DEFAULT_SEEDS_MAIN}
        o2 = collect(st, regime, "O2", mb.A1_DEFAULT_SEEDS_MAIN, rmse, kind="default")
        out[f"{regime}|O2_oracle_default"] = {"rmse50_mean": float(np.mean(o2)), "note": "k fixed at true 1.0, non-deployable, default hyperparameters"}
        for m in ["M2", "M4", "P25"]:
            dm = collect(st, regime, m, mb.A1_DEFAULT_SEEDS_MAIN, rmse, kind="default")
            d = np.asarray(dm) - np.asarray(o2)
            out[f"{regime}|{m}_default_minus_O2"] = {"mean_difference": float(d.mean()), "method_lower_in_draws": int((d < 0).sum()), "p_signflip_exploratory": signflip_p(d)}
    return out


def ablations(st):
    out = {}
    for regime in PRIMARY_REGIMES:
        for m in mb.ABLATION_METHODS:
            base = [st.rec(st.default(d, regime, m, mb.TUNE_SEED)) for d in mb.A1_ABLATION_DRAWS]
            b_r = np.array([rmse(r) for r in base])
            b_k = np.array([kerr(r) for r in base])
            out[f"{regime}|{m}|base"] = {"rmse50_mean": float(b_r.mean()), "abs_k_error_mean": float(b_k.mean()), "hp": "hidden 16, iterations 180, horizon 5, default penalty"}
            for key, vals in mb.ABLATIONS.items():
                for v in vals:
                    rs, ks = [], []
                    for d in mb.A1_ABLATION_DRAWS:
                        sp = mb.spec(d, regime, m, mb.TUNE_SEED, **mb.default_hp(m), **{key: v})
                        r = st.rec(sp)
                        rs.append(rmse(r)); ks.append(kerr(r))
                    rs, ks = np.array(rs), np.array(ks)
                    out[f"{regime}|{m}|{key}={v}"] = {"rmse50_mean": float(rs.mean()), "abs_k_error_mean": float(ks.mean()),
                                                      "rmse_diff_vs_base": float((rs - b_r).mean()), "lower_than_base_in_draws": int((rs < b_r).sum()), "of_draws": len(rs),
                                                      "k_error_diff_vs_base": float((ks - b_k).mean())}
    return out


# ---------- calibration and failure detection ----------
def _truth_pos(root, draw, regime, split):
    states, _, _ = read_set(mb.phase_root(root) / "draws" / str(draw), regime, split)
    return states[:, list(SAVE_STEPS), 0]


def _members(st, draw, regime, method, split):
    preds = []
    for s in ALL5:
        sp = st.final(draw, regime, method, s)
        arr = np.load(st.jd(sp) / "arrays.npz")
        preds.append(arr[f"pred_{split}"][:, :, 0])
    return np.stack(preds)  # members, n, steps, coords


def calibration(st):
    levels = np.asarray(ANALYSIS_PROTOCOL["calibration"]["levels"])
    from scipy.stats import norm
    zl = norm.ppf(0.5 + levels / 2)
    out, fail = {}, {}
    for regime in PRIMARY_REGIMES:
        for m in K_METHODS:
            cov_runs, crps_runs, ece_runs, conf_cov, conf_w, naive_w, nominal90 = [], [], [], [], [], [], []
            auc200, auc50, prev, pool = [], [], [], {"s200": [], "s50": [], "y": []}
            for d in mb.DRAWS:
                pv = _members(st, d, regime, m, "val")
                pt = _members(st, d, regime, m, "test")
                yv, yt = _truth_pos(st.root, d, regime, "val"), _truth_pos(st.root, d, regime, "test")
                mu_v, sd_v = pv.mean(0), np.maximum(pv.std(0, ddof=1), 1e-8)
                mu_t, sd_t = pt.mean(0), np.maximum(pt.std(0, ddof=1), 1e-8)
                zt = (yt - mu_t) / sd_t
                cov = np.array([[np.mean(np.abs(zt[:, si]) <= zz) for zz in zl] for si in range(zt.shape[1])])  # steps x levels
                cov_runs.append(cov)
                ece_runs.append(np.mean(np.abs(cov - levels[None]), axis=1))
                crps = sd_t * (zt * (2 * ndtr(zt) - 1) + 2 * np.exp(-0.5 * zt ** 2) / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))
                crps_runs.append(crps.mean(axis=(0, 2)))
                c = np.quantile(np.abs((yv - mu_v) / sd_v).reshape(len(yv), len(SAVE_STEPS), -1).transpose(1, 0, 2).reshape(len(SAVE_STEPS), -1), 0.9, axis=1)
                conf_cov.append([float(np.mean(np.abs(zt[:, si]) <= c[si])) for si in range(len(c))])
                conf_w.append([float(np.mean(2 * c[si] * sd_t[:, si])) for si in range(len(c))])
                naive_w.append([float(np.mean(2 * norm.ppf(0.95) * sd_t[:, si])) for si in range(len(c))])
                nominal90.append(cov[:, list(levels).index(0.9)].tolist())
                err200 = np.sqrt(np.mean((mu_t[:, 2] - yt[:, 2]) ** 2, axis=-1))
                y = err200 > FAIL_T
                s200, s50 = sd_t[:, 2].mean(axis=-1), sd_t[:, 1].mean(axis=-1)
                prev.append(float(y.mean()))
                auc200.append(auroc(s200, y)); auc50.append(auroc(s50, y))
                pool["s200"] += s200.tolist(); pool["s50"] += s50.tolist(); pool["y"] += y.tolist()
            cov_m = np.mean(cov_runs, axis=0)
            key = f"{regime}|{m}"
            out[key] = {"steps": list(SAVE_STEPS), "levels": levels.tolist(),
                        "coverage_by_step_and_level": cov_m.tolist(),
                        "coverage_at_nominal_90_by_step_mean": np.mean(nominal90, axis=0).tolist(),
                        "ece_by_step_mean": np.mean(ece_runs, axis=0).tolist(),
                        "crps_by_step_mean": np.mean(crps_runs, axis=0).tolist(),
                        "conformal_coverage_by_step_mean": np.mean(conf_cov, axis=0).tolist(),
                        "conformal_interval_width_by_step": np.mean(conf_w, axis=0).tolist(),
                        "naive_gaussian90_width_by_step": np.mean(naive_w, axis=0).tolist(),
                        "draws": len(cov_runs)}
            valid200 = [a for a in auc200 if a is not None]
            valid50 = [a for a in auc50 if a is not None]
            fail[key] = {"failure_prevalence_mean": float(np.mean(prev)), "draws_with_both_classes_step200_score": len(valid200),
                         "auroc_step200_std_draw_mean": float(np.mean(valid200)) if valid200 else None,
                         "auroc_step50_std_draw_mean": float(np.mean(valid50)) if valid50 else None,
                         "auroc_step200_std_pooled": auroc(pool["s200"], pool["y"]), "auroc_step50_std_pooled": auroc(pool["s50"], pool["y"]),
                         "pooled_trajectories": len(pool["y"]), "pooled_failures": int(np.sum(pool["y"]))}
    return out, fail


def failure_ood(st):
    """Exploratory. The frozen test-split label has no positives, so the same detector is also scored on the three OOD splits."""
    out = {}
    for regime in PRIMARY_REGIMES:
        for m in K_METHODS:
            for split in OOD:
                s200, s50, ys, prev = [], [], [], []
                for d in mb.DRAWS:
                    pt = _members(st, d, regime, m, split)
                    yt = _truth_pos(st.root, d, regime, split)
                    mu, sd = pt.mean(0), np.maximum(pt.std(0, ddof=1), 1e-8)
                    y = np.sqrt(np.mean((mu[:, 2] - yt[:, 2]) ** 2, axis=-1)) > FAIL_T
                    ys += y.tolist(); s200 += sd[:, 2].mean(axis=-1).tolist(); s50 += sd[:, 1].mean(axis=-1).tolist(); prev.append(float(y.mean()))
                out[f"{regime}|{m}|{split}"] = {"failure_prevalence_mean": float(np.mean(prev)), "pooled_trajectories": len(ys), "pooled_failures": int(np.sum(ys)),
                                                "auroc_step200_std_pooled": auroc(s200, ys), "auroc_step50_std_pooled": auroc(s50, ys)}
    return out


# ---------- run ----------
def run(root):
    root = Path(root)
    pr = mb.phase_root(root)
    left = [j for g in plan_items(root).values() for j, _, _ in g
            if not (pr / "models" / str(g[0][2]["draw"]) / j / "eval.json").exists()]
    if left:
        raise SystemExit(f"evaluation incomplete: {len(left)} records missing")
    ap = pr / "analysis"
    ap.mkdir(exist_ok=True)
    mb.frozen(ap / "ANALYSIS_PROTOCOL.json", ANALYSIS_PROTOCOL)
    st = Store(root)
    res = {"protocol": ANALYSIS_PROTOCOL["id"]}
    res["primary_core_seeds"] = primary(st, lambda m: CORE)
    res["primary_sensitivity_all_seeds"] = primary(st, lambda m: ALL5 if m in K_METHODS else CORE)
    res["tables_tuned_arm_R1_R2"] = tables(st)
    res["controls_R0_R3_default_arm"] = controls(st)
    res["identification"] = identification(st)
    res["stress"] = stress(st)
    res["default_vs_tuned"] = default_vs_tuned(st)
    res["ablations"] = ablations(st)
    res["calibration"], res["failure_detection"] = calibration(st)
    res["failure_detection_ood_exploratory"] = failure_ood(st)
    failed = sorted(str(p) for p in (pr / "models").glob("*/*/failed.json"))
    res["failed_jobs"] = failed
    out = ap / "ANALYSIS.json"
    out.write_text(json.dumps(res, indent=1))
    (ap / "ANALYSIS.sha256").write_text(hashlib.sha256(out.read_bytes()).hexdigest() + "  ANALYSIS.json\n")
    return {"written": str(out), "primary_rejections": sum(r["reject_at_0.05"] for r in res["primary_core_seeds"]), "failed_jobs": len(failed)}


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--root", default=".")
    print(json.dumps(run(ap_.parse_args().root)))
