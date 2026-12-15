"""Phase 22 analysis. Reads only finished, evaluated jobs. Implements the four test families frozen in PROTOCOL.

Differences are first minus second. Every test is an exact two-sided sign-flip over the 10 data draws with Holm
correction inside its family. Anything else is exploratory and labelled so.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import matched_budget21 as mb
from . import phase22_gauge as g
from .matched_budget21_analysis import signflip_p, holm, boot_ci, spearman

D = g.DRAWS


def out_dir(root):
    return g.phase_root(root) / "analysis"


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}

    def ev(self, s):
        j = g.jid(s)
        if j not in self.cache:
            p = g.job_dir(self.root, s) / "eval.json"
            d = g.job_dir(self.root, s) / "done.json"
            self.cache[j] = (json.loads(p.read_text()), json.loads(d.read_text())) if p.exists() and d.exists() else None
        return self.cache[j]

    def need(self, s):
        r = self.ev(s)
        if r is None:
            raise RuntimeError(f"missing evaluated job {g.jid(s)} {s}")
        return r


def rm50(r):
    return r[0]["sets"]["test"]["pos_rmse"]["50"]


def kerr(r):
    return abs(r[0]["fitted_k"] - 1.0)


def test_row(name, diffs, extra=None):
    d = np.asarray(diffs, float)
    row = {"test": name, "mean_difference": float(d.mean()), "first_lower_in_draws": int((d < 0).sum()), "of_draws": int(len(d)),
           "p_raw": signflip_p(d), "ci95_bootstrap": boot_ci(d)}
    if extra:
        row.update(extra)
    return row


def finish(rows):
    adj = holm([r["p_raw"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = a
        r["result"] = "rejected" if a < 0.05 else "not rejected"
    return rows


# ---------------------------------------------------------------- FB
def slope(xs, ys):
    return float(np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)[0])


def family_B(st):
    rows, detail = [], {}
    for m in ("M2", "M4", "M5"):
        for r in g.MAIN_REGIMES:
            slopes, keff_slopes = [], []
            by_ki = {k: [] for k in g.K_INITS}
            for d in D:
                ks, ke = [], []
                for ki in g.K_INITS:
                    rec = st.need(g.spec(d, r, m, g.SEED_BCD, k_init=ki))
                    ks.append(rec[0]["fitted_k"])
                    ke.append(abs(rec[0]["effective"]["k_eff"] - 1.0))
                    by_ki[ki].append(rec[0]["fitted_k"])
                slopes.append(slope(g.K_INITS, ks))
                keff_slopes.append(slope(g.K_INITS, ke))
            rows.append(test_row(f"{m} {r}", slopes, {"statistic": "OLS slope of fitted k on k_init, per draw"}))
            detail[f"{m}|{r}"] = {"mean_fitted_k_by_k_init": {str(k): float(np.mean(v)) for k, v in by_ki.items()},
                                  "sd_fitted_k_by_k_init": {str(k): float(np.std(v, ddof=1)) for k, v in by_ki.items()},
                                  "exploratory_slope_of_abs_keff_error_on_k_init": test_row("keff", keff_slopes),
                                  "per_draw_slopes": slopes}
    finish(rows)
    s_m2 = np.asarray(detail["M2|R2"]["per_draw_slopes"])
    s_m4 = np.asarray(detail["M4|R2"]["per_draw_slopes"])
    desc = test_row("slope(M4) - slope(M2), R2, descriptive", s_m4 - s_m2)
    return {"tests": rows, "detail": detail, "descriptive_M4_minus_M2_slope_R2": desc}


# ---------------------------------------------------------------- FC
def logr(r):
    return float(np.log(rm50(r)))


def family_C(st):
    def pair(a, b, n, reg):
        return [logr(st.need(g.spec(d, reg, a, g.SEED_BCD, n_train=n))) - logr(st.need(g.spec(d, reg, b, g.SEED_BCD, n_train=n))) for d in D]
    rows = []
    for a, b, n in (("M2", "M0", 10), ("M2", "M0", 200)):
        for reg in g.MAIN_REGIMES:
            rows.append(test_row(f"{a}-{b} n={n} {reg}", pair(a, b, n, reg)))
    for a, b, n in (("M1", "M2", 10), ("M5", "M2", 10)):
        for reg in g.MAIN_REGIMES:
            rows.append(test_row(f"{a}-{b} n={n} {reg}", pair(a, b, n, reg)))
    finish(rows)
    table = {}
    for reg in g.MAIN_REGIMES:
        for m in ("M0", "M1", "M2", "M4", "M5"):
            for n in g.N_TRAINS:
                v = [rm50(st.need(g.spec(d, reg, m, g.SEED_BCD, n_train=n))) for d in D]
                table[f"{reg}|{m}|{n}"] = {"mean_rmse50": float(np.mean(v)), "median_rmse50": float(np.median(v)), "sd": float(np.std(v, ddof=1))}
    cross = {}
    for reg in g.MAIN_REGIMES:
        for a in ("M2", "M5"):
            wins = {}
            for n in g.N_TRAINS:
                wins[str(n)] = int(sum(rm50(st.need(g.spec(d, reg, a, g.SEED_BCD, n_train=n))) < rm50(st.need(g.spec(d, reg, "M0", g.SEED_BCD, n_train=n))) for d in D))
            cross[f"{a} beats M0|{reg}"] = wins
    return {"tests": rows, "table_exploratory": table, "draws_where_method_beats_M0_exploratory": cross}


# ---------------------------------------------------------------- FE
def family_E(st):
    def val(d, reg, m, fn):
        return float(np.mean([fn(st.need(g.spec(d, reg, m, s))) for s in g.SEEDS_E]))
    rows = []
    for metric, fn in (("abs k error vs 1.0", kerr), ("log position RMSE step 50", logr)):
        for b in ("M2", "M4"):
            for reg in g.MAIN_REGIMES:
                rows.append(test_row(f"{metric}: M5-{b} {reg}", [val(d, reg, "M5", fn) - val(d, reg, b, fn) for d in D]))
    finish(rows)
    summary = {}
    for reg in g.MAIN_REGIMES:
        for m in ("M2", "M4", "M5"):
            summary[f"{reg}|{m}"] = {"abs_k_error_mean": float(np.mean([val(d, reg, m, kerr) for d in D])),
                                     "rmse50_mean": float(np.mean([val(d, reg, m, rm50) for d in D])),
                                     "fitted_k_mean": float(np.mean([val(d, reg, m, lambda r: r[0]["fitted_k"]) for d in D])),
                                     "k_eff_mean": float(np.mean([val(d, reg, m, lambda r: r[0]["effective"]["k_eff"]) for d in D]))}
    ood = {}
    for reg in g.MAIN_REGIMES:
        for m in ("M2", "M4", "M5"):
            for S in ("ood_energy", "ood_size", "ood_topology"):
                for h in ("50", "200"):
                    v = [np.mean([st.need(g.spec(d, reg, m, s))[0]["sets"][S]["pos_rmse"][h] for s in g.SEEDS_E]) for d in D]
                    ood[f"{reg}|{m}|{S}|{h}"] = float(np.mean(v))
    ctrl = {}
    for reg in g.CTRL_REGIMES:
        for m in ("M2", "M4", "M5"):
            rs = [st.need(g.spec(d, reg, m, g.SEED_BCD)) for d in D]
            ctrl[f"{reg}|{m}"] = {"rmse50_mean": float(np.mean([rm50(r) for r in rs])), "fitted_k_mean": float(np.mean([r[0]["fitted_k"] for r in rs])),
                                  "k_eff_mean": float(np.mean([r[0]["effective"]["k_eff"] for r in rs]))}
    return {"tests": rows, "summary": summary, "ood_exploratory_mean_rmse": ood, "controls_exploratory": ctrl}


# ---------------------------------------------------------------- FD
def knockout_phase21(root):
    from . import matched_budget21_eval as ev
    import torch
    sel = mb.load_selection(root)["selected"]
    out = {}
    for d in D:
        for reg in g.MAIN_REGIMES:
            x, e, dt = ev.read_set(mb.phase_root(root) / "draws" / str(d), reg, "test")
            for m in ("M2", "M3", "M4", "P25"):
                hp = sel[f"{d}|{reg}|{m}"]["hp_override"]
                for sd in mb.CORE_SEEDS:
                    s = mb.spec(d, reg, m, sd, **hp)
                    model = ev.load_model(mb.job_dir(root, s) / "model.pt")
                    eff = g.effective(model)
                    rec = {"fitted_k": float(model.k.detach()), **eff, "rmse50": {}}
                    for sc in g.KNOCK_SCALES:
                        mm = __import__("copy").deepcopy(model)
                        mm.residual = g.ScaledResidual(model.residual, sc)
                        pred = ev.roll(mm, x[:, 0], e, dt, 50)
                        r, _ = ev.summarize(pred, x, (50,))
                        rec["rmse50"][str(sc)] = r["pos_rmse"]["50"]
                    rec["share"] = g.residual_share(model, torch.from_numpy(x), torch.from_numpy(e))["share"]
                    out[f"{d}|{reg}|{m}|{sd}"] = rec
    return out


def family_D(root):
    ko = knockout_phase21(root)

    def per_draw(m, reg):
        vals = []
        for d in D:
            v = [np.log(ko[f"{d}|{reg}|{m}|{sd}"]["rmse50"]["0.0"] / ko[f"{d}|{reg}|{m}|{sd}"]["rmse50"]["1.0"]) for sd in mb.CORE_SEEDS]
            vals.append(float(np.mean(v)))
        return np.asarray(vals)
    rows = []
    for b in ("M4", "P25"):
        for reg in g.MAIN_REGIMES:
            rows.append(test_row(f"M2-{b} {reg}", per_draw("M2", reg) - per_draw(b, reg)))
    finish(rows)
    curve, share, hpi, lkr = {}, {}, [], []
    for reg in g.MAIN_REGIMES:
        for m in ("M2", "M3", "M4", "P25"):
            recs = [ko[f"{d}|{reg}|{m}|{sd}"] for d in D for sd in mb.CORE_SEEDS]
            curve[f"{reg}|{m}"] = {sc: float(np.exp(np.mean([np.log(r["rmse50"][sc]) for r in recs]))) for sc in map(str, g.KNOCK_SCALES)}
            share[f"{reg}|{m}"] = {"residual_force_share_mean": float(np.mean([r["share"] for r in recs])),
                                   "hidden_stiffness_index_mean": float(np.mean([r["residual_linear_slope"] / r["k_eff"] for r in recs])),
                                   "fitted_k_mean": float(np.mean([r["fitted_k"] for r in recs]))}
            for r in recs:
                hpi.append(r["residual_linear_slope"] / r["k_eff"])
                lkr.append(np.log(r["rmse50"]["0.0"] / r["rmse50"]["1.0"]))
    return {"tests": rows, "knockout_geometric_mean_rmse50_by_scale_exploratory": curve, "residual_share_and_index_exploratory": share,
            "spearman_hidden_stiffness_index_vs_log_knockout_ratio_exploratory": {"rho": spearman(hpi, lkr), "n_models": len(hpi)},
            "hidden_stiffness_index_definition": "residual linear slope in d divided by the total effective stiffness k_eff. Uses model quantities only, no truth."}


def run(root):
    root = Path(root)
    st = Store(root)
    proto = json.loads((g.phase_root(root) / "FROZEN_PROTOCOL.json").read_text())
    res = {"protocol": proto["id"], "protocol_sha256": g.sha(proto),
           "analysis_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "FB_init_dependence": family_B(st), "FC_data_efficiency": family_C(st), "FE_gauge_fix": family_E(st),
           "FD_knockout_phase21": family_D(root)}
    allp = [t["p_raw"] for k in ("FB_init_dependence", "FC_data_efficiency", "FE_gauge_fix", "FD_knockout_phase21") for t in res[k]["tests"]]
    res["sensitivity_holm_over_all_26_tests"] = holm(allp)
    failed = [str(p.parent.name) for p in (g.phase_root(root) / "models").glob("*/*/failed.json")]
    res["failed_jobs"] = failed
    od = out_dir(root)
    od.mkdir(parents=True, exist_ok=True)
    (od / "ANALYSIS.json").write_text(json.dumps(res, indent=2))
    (od / "ANALYSIS.sha256").write_text(hashlib.sha256((od / "ANALYSIS.json").read_bytes()).hexdigest() + "\n")
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    r = run(a.root)
    for k in ("FB_init_dependence", "FC_data_efficiency", "FE_gauge_fix", "FD_knockout_phase21"):
        print(k)
        for t in r[k]["tests"]:
            print("  ", t["test"], round(t["mean_difference"], 5), t["first_lower_in_draws"], t["p_raw"], t["p_holm"], t["result"])
