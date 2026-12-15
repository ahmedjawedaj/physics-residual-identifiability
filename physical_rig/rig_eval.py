"""Zero-shot evaluation of the frozen graph models on a validated rig dataset.

Usage: python physical_rig/rig_eval.py DATASET_DIR --out report.json [--plan physical_rig/analysis_plan.json] [--allow-demo]

What it does
  1. Runs the rig validator. A dataset that fails the structure checks is refused.
  2. Refuses a synthetic demo set unless --allow-demo is given, and then stamps every output
     "SYNTHETIC DEMO, NOT MEASURED, NOT D4 EVIDENCE".
  3. Evaluates only held-out trials for the primary result. Development trials are reported separately.
  4. Checks every checkpoint against the frozen manifest hash and the dataset freeze record.
  5. Forecasts the last mass from the release state with each frozen model, no fitting, and
     compares with persistence and a nominal undamped linear model.
  6. Paired exact sign-flip test over condition-level means, one test per regime, Holm over regimes.
"""
import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import rig_validate  # noqa: E402
from e2lab.models import GraphDynamics  # noqa: E402

STAMP_DEMO = "SYNTHETIC DEMO, NOT MEASURED, NOT D4 EVIDENCE"
MAX_NODE_DT = 0.05  # nondimensional step used in training


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Clamped(torch.nn.Module):
    """Wrap a frozen model so the wall nodes never accelerate."""
    def __init__(self, inner, keep):
        super().__init__()
        self.inner = inner
        self.register_buffer("keep", keep)

    def forward(self, state, edges):
        return self.inner(state, edges) * self.keep


def config_map(manifest):
    ap = manifest["apparatus"]
    springs = {c["id"]: c for c in ap["spring_configs"]}
    masses = {c["id"]: c for c in ap["mass_configs"]}
    return springs, masses


def scales(spring, masses_kg, displacement, amp_nd):
    k = float(spring.get("k_nominal_N_per_m"))
    k_wall = float(spring.get("k_wall_N_per_m", k))
    k_c = float(spring.get("k_coupling_N_per_m", k))
    m_ref = float(np.mean(masses_kg))
    return {"L": displacement / amp_nd, "tau": math.sqrt(m_ref / k), "k": k, "k_wall": k_wall, "k_c": k_c, "m": list(map(float, masses_kg))}


def nominal_linear(sc, x0, n, dt):
    """Undamped linear model with nominal stiffness and masses (reference, not a frozen model)."""
    m1, m2 = sc["m"]
    kw, kc = sc["k_wall"], sc["k_c"]
    K = np.array([[-(kw + kc) / m1, kc / m1], [kc / m2, -(kw + kc) / m2]])
    w, V = np.linalg.eig(np.block([[np.zeros((2, 2)), np.eye(2)], [K, np.zeros((2, 2))]]))
    Vi = np.linalg.inv(V)
    s0 = np.array([x0[0], x0[1], 0.0, 0.0])
    return np.array([(V @ np.diag(np.exp(w * i * dt)) @ Vi @ s0).real[1] for i in range(n)])


def forecast_batch(model, x0_nd, n, dt_nd):
    """Roll the clamped 4-node chain (wall, m1, m2, wall) for a batch of trials, each with its own nondimensional step.
    x0_nd: [B,2] release positions of m1 and m2. dt_nd: [B]. Returns [B,n] nondimensional x2."""
    edges = torch.tensor([[0, 1], [1, 2], [2, 3]])
    dt_nd = torch.as_tensor(dt_nd, dtype=torch.float32)
    sub = max(1, int(math.ceil(float(dt_nd.max()) / MAX_NODE_DT)))
    h = (dt_nd / sub).view(-1, 1, 1)
    b = len(dt_nd)
    s = torch.zeros(b, 2, 4)
    s[:, 0, 1] = torch.as_tensor(x0_nd[:, 0], dtype=torch.float32)
    s[:, 0, 2] = torch.as_tensor(x0_nd[:, 1], dtype=torch.float32)
    out = [s[:, 0, 2].clone()]
    with torch.no_grad():
        for _ in range(n - 1):
            for _ in range(sub):
                k1 = model(s, edges)
                k2 = model(s + 0.5 * h * k1, edges)
                k3 = model(s + 0.5 * h * k2, edges)
                k4 = model(s + h * k3, edges)
                s = s + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            out.append(s[:, 0, 2].clone())
    return torch.stack(out, dim=1).numpy()


def exact_signflip(d, exact_max=22, mc_draws=200000, seed=659):
    """Two-sided sign-flip p for mean(d) = 0, exact up to exact_max conditions, Monte Carlo above.
    Returns (p, floor, method). Non-finite input is an error, never a result."""
    d = np.asarray(d, float)
    if d.size == 0 or not np.all(np.isfinite(d)):
        raise ValueError("sign-flip test needs finite paired differences")
    c = len(d)
    obs = abs(d.mean())
    tol = obs * (1 - 1e-12)
    if c <= exact_max:
        total, hits, bits = 2 ** c, 0, np.arange(c)
        for start in range(0, total, 1 << 16):
            idx = np.arange(start, min(total, start + (1 << 16)))
            signs = 1.0 - 2.0 * ((idx[:, None] >> bits) & 1)
            hits += int(np.sum(np.abs(signs @ d) / c >= tol))
        return hits / total, 2.0 / total, "exact"
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(mc_draws // 20000):
        signs = rng.choice((-1.0, 1.0), size=(20000, c))
        hits += int(np.sum(np.abs(signs @ d) / c >= tol))
    n = (mc_draws // 20000) * 20000
    return (hits + 1) / (n + 1), 1.0 / (n + 1), "monte_carlo_seed%d_draws%d" % (seed, n)


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def refuse(code, msg):
    print("REFUSED: " + msg)
    sys.exit(code)


DEMO_WORDS = ("synthetic", "demo", "placeholder", "simulated", "simulation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default=str(HERE / "analysis_plan.json"))
    ap.add_argument("--allow-demo", action="store_true")
    ap.add_argument("--roles", default="heldout", help="session role used for the primary result (must be heldout for physical data)")
    ap.add_argument("--include-dev", action="store_true", help="also evaluate the other session roles (slower, secondary tables)")
    a = ap.parse_args()
    d = Path(a.dataset)
    plan = json.loads(Path(a.plan).read_text())
    plan_sha = sha_file(a.plan)
    val = rig_validate.run(d)
    if not val["structural_pass"]:
        refuse(2, "dataset fails the structure checks, see rig_validate.py")
    m = json.loads((d / "manifest.json").read_text())
    demo = m.get("origin") != "physical"
    if demo and not a.allow_demo:
        refuse(3, "origin is %r. Pass --allow-demo to run the pipeline on a synthetic set (output will be stamped)." % m.get("origin"))

    mm = ROOT / plan["model_manifest"]
    mm_sha = sha_file(mm)
    freeze = m["freeze"]
    freeze_ok = freeze.get("model_manifest_sha256") == mm_sha
    plan_ok = freeze.get("analysis_plan_sha256") == plan_sha
    warnings = []
    if not demo:
        text = " ".join(str(x) for x in (m.get("note", ""), freeze.get("statement", ""), m["apparatus"].get("description", ""))).lower()
        hit = [w for w in DEMO_WORDS if w in text]
        if hit:
            refuse(8, "a physical dataset carries demo wording in note, freeze statement or apparatus description (%s)" % ", ".join(hit))
        if not freeze_ok:
            refuse(7, "freeze record model_manifest_sha256 does not equal the frozen model manifest")
        if not plan_ok:
            refuse(7, "freeze record analysis_plan_sha256 does not equal the sha256 of the plan used (%s)" % plan_sha[:16])
        if a.roles != "heldout":
            refuse(10, "the primary result for physical data must use the heldout role")
        if m["apparatus"].get("equilibrium_zeroed") is not True:
            refuse(11, "apparatus.equilibrium_zeroed must be true: positions must be measured from the rest equilibrium")
    if any(str(s.get("unit")) != "m" for s in m["sensors"]):
        refuse(11, "every sensor unit must be m, apply the calibration scale before building the dataset")

    frozen = {Path(c["path"]).as_posix(): c["sha256"] for c in json.loads(mm.read_text())["checkpoints"]}
    try:
        springs, masses = config_map(m)
    except (KeyError, TypeError) as e:
        refuse(11, "malformed apparatus block (%r)" % e)
    roles = {s["id"]: s["role"] for s in m["sessions"]}
    ids = [(r, v, s) for r in plan["regimes"] for v in plan["variants"] for s in plan["seeds"]]
    models, bad = {}, []
    for r, v, s in ids:
        p = ROOT / "results" / r / v / ("seed_%d" % s) / "model.pt"
        rel = p.relative_to(ROOT).as_posix()
        if not p.is_file() or frozen.get(rel) != sha_file(p):
            bad.append(rel)
            continue
        ck = torch.load(p, map_location="cpu", weights_only=True)
        net = GraphDynamics(ck["variant"], hidden=ck["hidden"]).eval()
        net.load_state_dict(ck["weights"])
        models[(r, v, s)] = Clamped(net, torch.tensor([0.0, 1.0, 1.0, 0.0]).view(1, 1, 4))
    if bad:
        refuse(4, "%d checkpoints missing or not equal to the frozen manifest, first: %s" % (len(bad), bad[0]))

    prep, excluded = [], {}
    all_ones, all_zero_missing = True, True
    for t in m["trials"]:
        role = roles[t["session"]]
        if not t.get("usable", True):
            excluded[role] = excluded.get(role, 0) + 1
            continue
        if role != a.roles and not a.include_dev:
            continue
        cols = rig_validate.read_trial(d / t["file"])
        t_arr = np.array(cols["t"]); x1 = np.array(cols["x1"]); x2 = np.array(cols["x2"])
        miss = np.array(cols.get("missing", [0.0] * len(t_arr)))
        conf = np.array(cols.get("tracking_conf", [1.0] * len(t_arr)))
        all_ones &= bool(np.all(conf == 1.0)); all_zero_missing &= bool(np.all(miss == 0.0))
        r0 = t["rest_segment"][1]
        tail = plan["rest_tail_samples"]
        dt = float(np.median(np.diff(t_arr)))
        n = min(int(round(plan["horizon_s"] / dt)) + 1, len(t_arr) - r0)
        win = slice(max(0, r0 - tail), r0 + n)
        if not (np.all(np.isfinite(t_arr[win])) and np.all(np.isfinite(x1[win])) and np.all(np.isfinite(x2[win]))) or np.any(miss[win] != 0):
            refuse(6, "trial %s has missing or non-finite samples inside the analysis window" % t["id"])
        # release check: nothing moves before the marked release, motion starts soon after it
        half = max(5, r0 // 2)
        sig = max(float(np.std(np.concatenate([x1[:half], x2[:half]]) - np.concatenate([np.full(half, x1[:half].mean()), np.full(half, x2[:half].mean())]))), 1e-6)
        x0 = (float(np.mean(x1[max(0, r0 - tail):r0])), float(np.mean(x2[max(0, r0 - tail):r0])))
        dev = np.maximum(np.abs(x1 - x0[0]), np.abs(x2 - x0[1]))
        if np.any(dev[max(0, r0 - tail):r0] > plan["release_sigma"] * 1.2 * sig):
            refuse(9, "trial %s moves before its marked release instant" % t["id"])
        later = np.nonzero(dev[r0:] > plan["release_sigma"] * sig)[0]
        lag = (later[0] * dt) if len(later) else float("inf")
        if lag > plan["max_release_lag_s"]:
            refuse(9, "trial %s shows no motion within %.2f s of its marked release instant" % (t["id"], plan["max_release_lag_s"]))
        sc = scales(springs[t["spring_config"]], masses[t["mass_config"]]["masses_kg"], t["displacement_m"], plan["release_amplitude_nd"])
        prep.append({"t": t, "role": role, "x0": x0, "dt": dt, "n": n, "obs": x2[r0:], "sc": sc, "lag": lag})
    if not any(p["role"] == a.roles for p in prep):
        refuse(5, "no usable trials for role %s" % a.roles)

    rows, horizons = [], {}
    for role in sorted({p["role"] for p in prep}):
        grp = [p for p in prep if p["role"] == role]
        n_common = min(p["n"] for p in grp)
        dt_med = float(np.median([p["dt"] for p in grp]))
        horizons[role] = (n_common - 1) * dt_med
        if role == a.roles and horizons[role] < plan["horizon_s"] - dt_med:
            refuse(9, "shortest %s trial gives a horizon of %.2f s, the plan needs %.2f s" % (role, horizons[role], plan["horizon_s"]))
        start = len(rows)
        for p in grp:
            o = p["obs"][:n_common]
            rows.append({"id": p["t"]["id"], "role": role, "cond": "%s|%s|%.6f" % (p["t"]["spring_config"], p["t"]["mass_config"], round(p["t"]["displacement_m"], 6)), "n": n_common,
                         "persistence": float(np.sqrt(np.mean((o - p["x0"][1]) ** 2))),
                         "nominal_linear_undamped": float(np.sqrt(np.mean((nominal_linear(p["sc"], p["x0"], n_common, p["dt"]) - o) ** 2)))})
        x0_nd = np.array([[p["x0"][0] / p["sc"]["L"], p["x0"][1] / p["sc"]["L"]] for p in grp])
        dt_nd = [p["dt"] / p["sc"]["tau"] for p in grp]
        L = np.array([p["sc"]["L"] for p in grp]).reshape(-1, 1)
        obs_all = np.stack([p["obs"][:n_common] for p in grp])
        for key, net in models.items():
            err = np.sqrt(np.mean((forecast_batch(net, x0_nd, n_common, dt_nd) * L - obs_all) ** 2, axis=1))
            for r, e in zip(rows[start:], err):
                r["%s-%s-s%d" % key] = float(e)
    vals = [v for r in rows for k, v in r.items() if isinstance(v, float)]
    if not np.all(np.isfinite(vals)):
        refuse(6, "a forecast error is not finite, the run is not reported")

    def cond_means(role, name_fn):
        by = {}
        for r in rows:
            if r["role"] == role:
                by.setdefault(r["cond"], []).append(name_fn(r))
        return {c: float(np.mean(v)) for c, v in sorted(by.items())}

    def variant_series(role, regime, variant):
        return cond_means(role, lambda r: float(np.mean([r["%s-%s-s%d" % (regime, variant, s)] for s in plan["seeds"]])))

    trial_digest = hashlib.sha256("".join(sorted(t["sha256"] for t in m["trials"])).encode()).hexdigest()
    if demo:
        cls = STAMP_DEMO
    else:
        cls = "physical, attested" if val.get("d4_evidence_complete") else "physical, attestation missing"
    if all_ones and all_zero_missing:
        warnings.append("tracking_conf is exactly 1 and missing is exactly 0 in every trial read, which real tracking output almost never gives")
    report = {"plan_id": plan["plan_id"], "plan_sha256": plan_sha, "dataset": str(d), "dataset_origin": m.get("origin"), "evidence_class": cls, "warnings": warnings,
              "validator_structural_pass": True, "d4_evidence_complete": bool(val.get("d4_evidence_complete")),
              "freeze_record_matches_model_manifest": freeze_ok, "freeze_record_matches_plan": plan_ok,
              "model_manifest_sha256": mm_sha, "dataset_manifest_sha256": sha_file(d / "manifest.json"), "trial_hashes_digest": trial_digest,
              "checkpoints_verified": len(models), "primary_role": a.roles, "n_trials_primary": sum(r["role"] == a.roles for r in rows),
              "effective_horizon_s": horizons, "excluded_unusable_trials_by_role": excluded,
              "max_release_lag_s_seen": max(p["lag"] for p in prep), "tables": {}}
    for role in sorted({r["role"] for r in rows}):
        tab = {"persistence": cond_means(role, lambda r: r["persistence"]), "nominal_linear_undamped": cond_means(role, lambda r: r["nominal_linear_undamped"])}
        for reg in plan["regimes"]:
            for var in plan["variants"]:
                tab["%s-%s" % (reg, var)] = variant_series(role, reg, var)
        report["tables"][role] = tab
    prim = plan["primary_comparison"]
    tests = []
    tab = report["tables"][a.roles]
    conds = sorted(tab["persistence"])
    for reg in plan["regimes"]:
        ref, cand = tab["%s-%s" % (reg, prim["reference"])], tab["%s-%s" % (reg, prim["better_candidate"])]
        diff = np.array([ref[c] - cand[c] for c in conds])  # positive: candidate has lower RMSE
        if len(conds) >= 6:
            p, floor, method = exact_signflip(diff)
        else:
            p, floor, method = float("nan"), float("nan"), "not_testable_fewer_than_6_conditions"
        tests.append({"regime": reg, "n_conditions": len(conds), "method": method, "mean_rmse_reference": float(np.mean([ref[c] for c in conds])), "mean_rmse_candidate": float(np.mean([cand[c] for c in conds])), "mean_diff": float(diff.mean()), "p_raw": p, "p_floor": floor})
    ok = [i for i, t in enumerate(tests) if not math.isnan(t["p_raw"])]
    for i, h in zip(ok, holm([tests[i]["p_raw"] for i in ok])):
        tests[i]["p_holm"] = h
        tests[i]["significant_two_sided"] = h < prim["alpha"]
        tests[i]["candidate_significantly_better"] = bool(h < prim["alpha"] and tests[i]["mean_diff"] > 0)
        tests[i]["reference_significantly_better"] = bool(h < prim["alpha"] and tests[i]["mean_diff"] < 0)
    report["primary_mean_rmse"] = {k: float(np.mean(list(v.values()))) for k, v in tab.items()}
    report["primary_tests"] = tests
    report["notes"] = ["Zero-shot: no model was fitted on rig data.", "Condition = spring config, mass config and displacement. Wall nodes are clamped. Positions are metres from the rest equilibrium.",
                       "Mass differences and unequal springs are outside the frozen training distribution, so large errors are expected and are the finding, not a fault.",
                       "A relabelled synthetic set cannot be detected from the files alone, only a human attestation and the raw recordings can establish physical origin."] + ([STAMP_DEMO] if demo else [])
    Path(a.out).write_text(json.dumps(report, indent=1, default=float, allow_nan=False) + "\n")
    print(cls)
    print("trials", len(rows), "primary trials", report["n_trials_primary"], "checkpoints", len(models), "freeze matches model manifest:", freeze_ok, "plan:", plan_ok)
    for w in warnings:
        print("WARNING:", w)
    for t in tests:
        print("%s  ref %.4g  cand %.4g  p_raw %s  p_holm %s  (%s)" % (t["regime"], t["mean_rmse_reference"], t["mean_rmse_candidate"], t["p_raw"], t.get("p_holm"), t["method"]))


if __name__ == "__main__":
    main()
