"""Phase 22 exploratory extension analysis (Amendments A1, A2 and A3: arms G, H, N, K, S, L, P, Z, F).

Everything here is exploratory. These arms were added after the base Phase 22 results were seen, so no p value
below is confirmatory. Differences are first minus second on log position RMSE at step 50, exact two-sided
sign-flip over the 10 data draws, Holm inside each exploratory arm only. The primary ANALYSIS.json and its hash
are not touched.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import phase22_gauge as g
from .phase22_analysis import Store, test_row, finish, rm50, logr, out_dir
from .matched_budget21_analysis import boot_ci

D = g.DRAWS


def _vals(st, reg, m, **kw):
    return [st.need(g.spec(d, reg, m, g.SEED_BCD, **kw)) for d in D]


def _summ(recs):
    r50 = [rm50(r) for r in recs]
    ks = [r[0]["fitted_k"] for r in recs if r[0]["fitted_k"] is not None]
    ke = [r[0]["effective"]["k_eff"] for r in recs if r[0].get("effective")]
    out = {"mean_rmse50": float(np.mean(r50)), "median_rmse50": float(np.median(r50)), "sd_rmse50": float(np.std(r50, ddof=1))}
    if ks:
        out["mean_fitted_k"] = float(np.mean(ks))
        out["mean_abs_k_error"] = float(np.mean([abs(k - 1.0) for k in ks]))
    if ke:
        out["mean_k_eff"] = float(np.mean(ke))
        out["mean_abs_keff_error"] = float(np.mean([abs(k - 1.0) for k in ke]))
    return out


def arm_G(st):
    """Is M5 optimisation limited? M2 and M5 with more iterations and a faster k learning rate."""
    table, rows = {}, []
    base = {(reg, m): _vals(st, reg, m) for reg in g.MAIN_REGIMES for m in ("M2", "M5")}
    for reg in g.MAIN_REGIMES:
        for m in ("M2", "M5"):
            table[f"{reg}|{m}|180it|k_lr_x1"] = _summ(base[(reg, m)])
            for it, mult in g.EXT_G:
                recs = _vals(st, reg, m, iterations=it, k_lr_mult=mult)
                table[f"{reg}|{m}|{it}it|k_lr_x{mult:g}"] = _summ(recs)
                rows.append(test_row(f"{m} {reg} ({it}it, k_lr x{mult:g}) minus base 180it", [logr(a) - logr(b) for a, b in zip(recs, base[(reg, m)])]))
    for reg in g.MAIN_REGIMES:
        for it, mult in g.EXT_G:
            a = _vals(st, reg, "M5", iterations=it, k_lr_mult=mult)
            b = _vals(st, reg, "M2", iterations=it, k_lr_mult=mult)
            rows.append(test_row(f"M5 minus M2 {reg} at ({it}it, k_lr x{mult:g})", [logr(x) - logr(y) for x, y in zip(a, b)]))
    return {"table": table, "tests_exploratory": rows}


def arm_H(st):
    """Very small training sets, n = 2 and 5 trajectories."""
    table, rows = {}, []
    for reg in g.MAIN_REGIMES:
        for n in g.EXT_H:
            recs = {m: _vals(st, reg, m, n_train=n) for m in ("M0", "M1", "M2", "M5")}
            for m, rr in recs.items():
                table[f"{reg}|{m}|n={n}"] = _summ(rr)
            for a, b in (("M2", "M0"), ("M5", "M0"), ("M1", "M2"), ("M5", "M2")):
                rows.append(test_row(f"{a} minus {b} {reg} n={n}", [logr(x) - logr(y) for x, y in zip(recs[a], recs[b])]))
    return {"table": table, "tests_exploratory": rows}


def arm_N(st):
    """Observation noise on training and validation targets."""
    table, rows = {}, []
    for reg in g.MAIN_REGIMES:
        for n in g.EXT_N:
            clean = {m: _vals(st, reg, m, n_train=n) for m in ("M0", "M1", "M2", "M5")}
            for m, rr in clean.items():
                table[f"{reg}|{m}|n={n}|sigma=0"] = _summ(rr)
            for sg in g.EXT_SIGMAS:
                recs = {m: _vals(st, reg, m, n_train=n, noise=sg) for m in ("M0", "M1", "M2", "M5")}
                for m, rr in recs.items():
                    table[f"{reg}|{m}|n={n}|sigma={sg:g}"] = _summ(rr)
                for a, b in (("M2", "M0"), ("M5", "M0"), ("M1", "M2"), ("M5", "M2")):
                    rows.append(test_row(f"{a} minus {b} {reg} n={n} sigma={sg:g}", [logr(x) - logr(y) for x, y in zip(recs[a], recs[b])]))
    return {"table": table, "tests_exploratory": rows}


def _slope(xs, ys):
    return float(np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)[0])


def _sets(rec, name):
    return float(np.log(rec[0]["sets"][name]["pos_rmse"]["50"]))


def arm_K(st):
    """Tuned optimiser (180 it, k lr x10): does fitted k still follow k_init for M2 and not for M5?"""
    it, mult = g.EXT_K
    rows, detail = [], {}
    for reg in g.MAIN_REGIMES:
        for m in ("M2", "M5"):
            slopes, by = [], {k: [] for k in g.K_INITS}
            for d in D:
                ks = []
                for ki in g.K_INITS:
                    r = st.need(g.spec(d, reg, m, g.SEED_BCD, k_init=ki, iterations=it, k_lr_mult=mult))
                    ks.append(r[0]["fitted_k"])
                    by[ki].append(r[0]["fitted_k"])
                slopes.append(_slope(g.K_INITS, ks))
            rows.append(test_row(f"{m} {reg} slope of fitted k on k_init (180it, k_lr x10)", slopes))
            detail[f"{reg}|{m}"] = {"mean_fitted_k_by_k_init": {str(k): float(np.mean(v)) for k, v in by.items()},
                                    "mean_abs_k_error_by_k_init": {str(k): float(np.mean([abs(x - 1.0) for x in v])) for k, v in by.items()}}
    for reg in g.MAIN_REGIMES:
        for ki in g.K_INITS:
            a = [st.need(g.spec(d, reg, "M5", g.SEED_BCD, k_init=ki, iterations=it, k_lr_mult=mult)) for d in D]
            b = [st.need(g.spec(d, reg, "M2", g.SEED_BCD, k_init=ki, iterations=it, k_lr_mult=mult)) for d in D]
            rows.append(test_row(f"M5 minus M2 forecast {reg} k_init={ki:g} (180it, k_lr x10)", [logr(x) - logr(y) for x, y in zip(a, b)]))
            detail[f"{reg}|forecast|k_init={ki:g}"] = {"M5": _summ(a), "M2": _summ(b)}
    return {"tests_exploratory": rows, "detail": detail}


def arm_S(st):
    """Seed stability of M5 minus M2 at the tuned optimiser. Pooled rows use replication seeds 22 and 33 only.
    Seed 11 motivated Amendment A2, so it is shown per seed and in one clearly labelled three-seed test row."""
    it, mult = g.EXT_K
    rows, table = [], {}
    for reg in g.MAIN_REGIMES:
        for name in ("test", "ood_energy", "ood_size", "ood_topology"):
            per_seed = {}
            for sd in [g.SEED_BCD] + g.EXT_S_SEEDS:
                if name != "test" and sd == g.SEED_BCD:
                    continue  # the 40 seed-11 jobs at this setting were evaluated on test only (arm G ran first)
                a = [st.need(g.spec(d, reg, "M5", sd, iterations=it, k_lr_mult=mult)) for d in D]
                b = [st.need(g.spec(d, reg, "M2", sd, iterations=it, k_lr_mult=mult)) for d in D]
                diff = [_sets(x, name) - _sets(y, name) for x, y in zip(a, b)]
                per_seed[sd] = diff
                table[f"{reg}|{name}|seed={sd}"] = test_row(f"{reg} {name} seed {sd}", diff)
                table[f"{reg}|{name}|seed={sd}"]["p_raw_only_no_holm"] = table[f"{reg}|{name}|seed={sd}"].pop("p_raw")
            rep = [float(np.mean(col)) for col in zip(*[per_seed[sd] for sd in g.EXT_S_SEEDS])]
            rows.append(test_row(f"M5 minus M2 {reg} {name} (mean of replication seeds 22 and 33 per draw)", rep))
            if name == "test":
                three = [float(np.mean(col)) for col in zip(*per_seed.values())]
                rows.append(test_row(f"M5 minus M2 {reg} test (mean of seeds 11, 22, 33, includes the discovery seed)", three))
    return {"tests_exploratory": rows, "per_seed": table}


def _ols(xs, ys):
    return float(np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)[0])


def arm_L(st):
    """Dose response of fitted-k dependence on k_init against the k learning rate multiplier."""
    mults = [1.0] + [m for m in (3.0,)] + [10.0] + [30.0, 100.0]
    out, rows = {}, []
    for reg in g.MAIN_REGIMES:
        for m in ("M2", "M5"):
            for mult in mults:
                slopes, kmeans, errs, r50 = [], {ki: [] for ki in g.K_INITS}, [], []
                for d in D:
                    ks = []
                    for ki in g.K_INITS:
                        if mult == 1.0:
                            sp = g.spec(d, reg, m, g.SEED_BCD, k_init=ki)
                        elif mult == 10.0:
                            sp = g.spec(d, reg, m, g.SEED_BCD, k_init=ki, iterations=g.EXT_K[0], k_lr_mult=10.0)
                        else:
                            sp = g.spec(d, reg, m, g.SEED_BCD, k_init=ki, k_lr_mult=mult)
                        r = st.need(sp)
                        ks.append(r[0]["fitted_k"]); kmeans[ki].append(r[0]["fitted_k"]); errs.append(abs(r[0]["effective"]["k_eff"] - 1.0)); r50.append(np.log(rm50(r)))
                    slopes.append(_ols(g.K_INITS, ks))
                out[f"{reg}|{m}|x{mult:g}"] = {"mean_slope_fitted_k_on_k_init": float(np.mean(slopes)), "ci95_bootstrap_slope": boot_ci(np.asarray(slopes)),
                                               "mean_fitted_k_by_k_init": {str(k): float(np.mean(v)) for k, v in kmeans.items()},
                                               "mean_abs_keff_error": float(np.mean(errs)), "mean_log_rmse50": float(np.mean(r50))}
    return {"table": out, "note": "multiplier 1 is arm B, multiplier 10 is arm K, others are arm L. Descriptive, no test."}


def arm_P(st):
    """M4 residual penalty sweep, base optimiser."""
    out = {}
    for reg in g.MAIN_REGIMES:
        for pen in [0.01] + g.EXT_P_PENALTIES:
            slopes, kmeans, r50 = [], {ki: [] for ki in g.K_INITS}, []
            for d in D:
                ks = []
                for ki in g.K_INITS:
                    sp = g.spec(d, reg, "M4", g.SEED_BCD, k_init=ki) if pen == 0.01 else g.spec(d, reg, "M4", g.SEED_BCD, k_init=ki, penalty=pen)
                    r = st.need(sp)
                    ks.append(r[0]["fitted_k"]); kmeans[ki].append(r[0]["fitted_k"]); r50.append(np.log(rm50(r)))
                slopes.append(_ols(g.K_INITS, ks))
            out[f"{reg}|M4|penalty={pen:g}"] = {"mean_slope_fitted_k_on_k_init": float(np.mean(slopes)), "mean_fitted_k_by_k_init": {str(k): float(np.mean(v)) for k, v in kmeans.items()},
                                                 "mean_log_rmse50": float(np.mean(r50))}
    return {"table": out, "note": "Descriptive. Penalty 0.01 is arm B. Phase 21 selected larger penalties for M4 in R2."}


def arm_Z(st):
    """R0 and R3 at the tuned optimiser. R0 total linear stiffness 1.0, R3 total linear stiffness 1.30."""
    truth = {"R0": 1.0, "R3": 1.3}
    out, rows = {}, []
    for reg in g.CTRL_REGIMES:
        for m in ("M2", "M5"):
            recs = {ki: [st.need(g.spec(d, reg, m, g.SEED_BCD, k_init=ki, iterations=g.EXT_K[0], k_lr_mult=g.EXT_K[1])) for d in D] for ki in g.K_INITS}
            out[f"{reg}|{m}"] = {"true_total_linear_stiffness": truth[reg],
                                 "mean_fitted_k_by_k_init": {str(k): float(np.mean([r[0]["fitted_k"] for r in v])) for k, v in recs.items()},
                                 "mean_k_eff_by_k_init": {str(k): float(np.mean([r[0]["effective"]["k_eff"] for r in v])) for k, v in recs.items()},
                                 "mean_rmse50_by_k_init": {str(k): float(np.mean([rm50(r) for r in v])) for k, v in recs.items()}}
        for ki in g.K_INITS:
            a = [st.need(g.spec(d, reg, "M5", g.SEED_BCD, k_init=ki, iterations=g.EXT_K[0], k_lr_mult=g.EXT_K[1])) for d in D]
            b = [st.need(g.spec(d, reg, "M2", g.SEED_BCD, k_init=ki, iterations=g.EXT_K[0], k_lr_mult=g.EXT_K[1])) for d in D]
            rows.append(test_row(f"M5 minus M2 forecast {reg} k_init={ki:g} (tuned)", [logr(x) - logr(y) for x, y in zip(a, b)]))
    return {"table": out, "tests_exploratory": rows}


def arm_F(st):
    """Fresh optimiser seeds, M2 and M5, two learning rates, test and OOD splits."""
    rows, table = [], {}
    sets = ("test", "ood_energy", "ood_size", "ood_topology")
    for reg in g.MAIN_REGIMES:
        for lr_, mult in g.EXT_F_SETTINGS:
            for name in sets:
                per_seed = []
                for sd in g.EXT_F_SEEDS:
                    kw = dict(iterations=g.EXT_K[0], k_lr_mult=mult, lr=lr_)
                    a = [st.need(g.spec(d, reg, "M5", sd, **kw)) for d in D]
                    b = [st.need(g.spec(d, reg, "M2", sd, **kw)) for d in D]
                    diff = [_sets(x, name) - _sets(y, name) for x, y in zip(a, b)]
                    per_seed.append(diff)
                    table[f"{reg}|lr={lr_:g}|x{mult:g}|{name}|seed={sd}"] = {"mean_log_ratio_M5_over_M2": float(np.mean(diff)), "draws_M5_lower": int(sum(x < 0 for x in diff))}
                pooled = [float(np.mean(col)) for col in zip(*per_seed)]
                rows.append(test_row(f"M5 minus M2 {reg} {name} lr={lr_:g} k_lr x{mult:g} (mean of 5 fresh seeds per draw)", pooled,
                                     {"between_seed_sd_of_mean_difference": float(np.std([np.mean(x) for x in per_seed], ddof=1)),
                                      "seeds_with_M5_lower_on_average": int(sum(np.mean(x) < 0 for x in per_seed)), "of_seeds": len(per_seed)}))
        # M5 at the original tuned setting against M2 given the Phase 21 learning rate
        per_seed = []
        for sd in g.EXT_F_SEEDS:
            a = [st.need(g.spec(d, reg, "M5", sd, iterations=g.EXT_K[0], k_lr_mult=10.0, lr=0.012)) for d in D]
            b = [st.need(g.spec(d, reg, "M2", sd, iterations=g.EXT_K[0], k_lr_mult=10.0, lr=0.024)) for d in D]
            per_seed.append([logr(x) - logr(y) for x, y in zip(a, b)])
        rows.append(test_row(f"M5 (lr 0.012) minus M2 (lr 0.024) {reg} test, both k_lr x10 (mean of 5 fresh seeds per draw)", [float(np.mean(c)) for c in zip(*per_seed)]))
    return {"tests_exploratory": rows, "per_seed": table}


def run(root):
    root = Path(root)
    st = Store(root)
    amend = json.loads((g.phase_root(root) / "FROZEN_PROTOCOL_AMENDMENT_A1.json").read_text())
    res = {"protocol": "PHASE22_GAUGE_V1 + Amendments A1, A2, A3", "amendment_sha256": g.sha(amend),
           "status": "EXPLORATORY: arms added after base results were seen, no confirmatory claim",
           "analysis_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "G_m5_optimisation": arm_G(st), "H_tiny_data": arm_H(st), "N_noise": arm_N(st)}
    a2 = json.loads((g.phase_root(root) / "FROZEN_PROTOCOL_AMENDMENT_A2.json").read_text())
    res["amendment_a2_sha256"] = g.sha(a2)
    res["K_tuned_gauge_check"] = arm_K(st)
    res["S_seed_stability"] = arm_S(st)
    a3 = json.loads((g.phase_root(root) / "FROZEN_PROTOCOL_AMENDMENT_A3.json").read_text())
    res["amendment_a3_sha256"] = g.sha(a3)
    res["L_multiplier_dose_response"] = arm_L(st)
    res["P_m4_penalty_sweep"] = arm_P(st)
    res["Z_controls_R0_R3"] = arm_Z(st)
    res["F_fresh_seeds"] = arm_F(st)
    for k in ("G_m5_optimisation", "H_tiny_data", "N_noise", "K_tuned_gauge_check", "S_seed_stability", "Z_controls_R0_R3", "F_fresh_seeds"):
        finish(res[k]["tests_exploratory"])
    allrows = [t for k in ("G_m5_optimisation", "H_tiny_data", "N_noise", "K_tuned_gauge_check", "S_seed_stability", "Z_controls_R0_R3", "F_fresh_seeds") for t in res[k]["tests_exploratory"]]
    res["n_exploratory_tests"] = len(allrows)
    res["n_p_holm_below_0.05_within_arm_exploratory"] = sum(t["p_holm"] < 0.05 for t in allrows)
    od = out_dir(root)
    od.mkdir(parents=True, exist_ok=True)
    (od / "ANALYSIS_EXT.json").write_text(json.dumps(res, indent=2))
    (od / "ANALYSIS_EXT.sha256").write_text(hashlib.sha256((od / "ANALYSIS_EXT.json").read_bytes()).hexdigest() + "\n")
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    r = run(ap.parse_args().root)
    for k in ("S_seed_stability", "Z_controls_R0_R3", "F_fresh_seeds"):
        print(k)
        for t in r[k]["tests_exploratory"]:
            print("  ", t["test"], round(t["mean_difference"], 3), f'{t["first_lower_in_draws"]}/{t["of_draws"]}', round(t["p_holm"], 4), t["result"])
