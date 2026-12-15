"""Phase 20: does a learned residual help under stress? Frozen protocol, strong baselines.

Everything here is synthetic scalar-coordinate spring graphs generated locally. Nothing is measured,
external or independently reproduced. Methods per scenario and draw, all rolled out with the same RK4 step:
  lin     linear spring and damper, coefficients (k, c) by ridge on accelerations (the Phase 19 baseline form)
  cf      correct cubic form, coefficients (k, c, beta) by ridge (the Phase 18 baseline form)
  hyb_lin lin plus an edge-wise neural residual force g(d, w), trained on the baseline's acceleration residual
  hyb_cf  cf plus the same residual
Ridge penalties and the residual's checkpoint are chosen on a validation split only. Test splits are generated
from separate seed streams and read after fitting. The residual's step-0 checkpoint is the plain baseline, so a
hybrid can only differ from its baseline if validation says the residual helps.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
from torch import nn

from .physics import graph, initial_state

DT = 10.0 / 200
ORIGIN = 20
HORIZONS = (50, 100, 180)
CAP = 10.0  # RMSE recorded for a non-finite or exploding rollout, and the rollout is logged as a failure
COUNTS = {"train": 32, "val": 8, "test": 16}
BASE_RANGES = {"k": (0.8, 1.2), "c": (0.05, 0.15)}
SCENARIOS = {
    "S0_control":      {"beta": 0.25, "alpha": 0.0, "sigma": None, "amp": 0.55},
    "S1_cubic_0p75":   {"beta": 0.75, "alpha": 0.0, "sigma": None, "amp": 0.55},
    "S2_cubic_1p5":    {"beta": 1.5,  "alpha": 0.0, "sigma": None, "amp": 0.55},
    "S4_wrong_form":   {"beta": 0.25, "alpha": 0.5, "sigma": None, "amp": 0.55},
    "S5a_noise_0p01":  {"beta": 0.75, "alpha": 0.0, "sigma": 0.01, "amp": 0.55},
    "S5b_noise_0p03":  {"beta": 0.75, "alpha": 0.0, "sigma": 0.03, "amp": 0.55},
}
OOD = {  # evaluated only on models trained in S1_cubic_0p75
    "ood_amplitude": {"topology": "chain", "n": 6, "amp": 1.0, "params": "same"},
    "ood_parameters": {"topology": "chain", "n": 6, "amp": 0.55, "params": "shifted"},
    "ood_topology": {"topology": "ring", "n": 8, "amp": 0.55, "params": "same"},
}
METHODS = ("lin", "cf", "hyb_lin", "hyb_cf")
PRIMARY = [  # (scenario or ood split, horizon). Each cell gives two tests: hyb_lin vs lin, hyb_cf vs cf.
    ("S0_control", 50), ("S1_cubic_0p75", 50), ("S2_cubic_1p5", 50), ("S1_cubic_0p75", 100),
    ("S1_cubic_0p75", 180), ("S4_wrong_form", 50), ("S5b_noise_0p03", 50), ("ood_amplitude", 50)]
PROTOCOL = {
    "id": "RESIDUAL_STRESS20_V1",
    "draws": list(range(291000, 291016)),
    "scenarios": SCENARIOS, "ood": OOD, "methods": list(METHODS), "counts": COUNTS, "dt": DT, "origin": ORIGIN,
    "horizons": list(HORIZONS), "rollout_cap_rmse": CAP, "integrator": "RK4, one step per data step, all methods",
    "ridge_grid": [0.0, 1e-5, 1e-3, 1e-1], "coefficient_clip": [0.0, 5.0],
    "residual": {"net": "2-16-16-1 SiLU, zero-initialised output, edge-wise g(d,w) applied equal and opposite",
                 "parameters": 337, "optimizer": "Adam lr 5e-3 weight decay 1e-5", "updates": 800,
                 "checkpoints_every": 100, "selection": "min validation step-50 position MSE, step 0 (no residual) allowed"},
    "observation": {"clean": "full state, accelerations by central difference of velocity",
                    "noisy": "positions only plus Gaussian noise; Savitzky-Golay window 11 order 3 gives q, v, a; "
                             "forecast starts from the smoothed state; validation is scored against smoothed positions; test truth is the clean simulator"},
    "ood_parameter_ranges": {"k": [1.35, 1.65], "c": [0.22, 0.32], "beta": [0.9, 1.2]},
    "in_distribution_parameter_ranges": {"k": [0.8, 1.2], "c": [0.05, 0.15], "beta_factor": [0.72, 1.28]},
    "primary_family": [{"cell": c, "horizon": h, "tests": ["hyb_lin_minus_lin", "hyb_cf_minus_cf"]} for c, h in PRIMARY],
    "primary_metric": "draw-mean position RMSE at the stated step over all nodes and 16 test trajectories",
    "statistics": "exact two-sided sign-flip over 16 paired draw-level differences; Holm correction over the 16 primary tests; everything else exploratory",
    "reported_regardless": ["every scenario, horizon and method", "non-finite or capped rollouts", "wins where the residual hurts"],
    "claim_limits": "Synthetic, locally generated, one force family. M2 and the original mid-project results are not re-run or altered. "
                    "No external data, physical measurement, uncertainty calibration or independent reproduction.",
}


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen(path: Path, obj) -> None:
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(obj)):
            raise ValueError(f"frozen file differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2, sort_keys=True))


def exact_p(values) -> float:
    v = np.abs(np.asarray(values, dtype=float))
    obs = abs(np.sum(np.asarray(values, dtype=float)))
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(v))))
    return float(np.mean(np.abs(signs @ v) >= obs - 1e-15))


# ---------------------------------------------------------------- data
def field(y, edges, k, c, beta, alpha):
    n = len(y) // 2
    q, v = y[:n], y[n:]
    i, j = edges.T
    d, w = q[j] - q[i], v[j] - v[i]
    f = k * d + c * w + beta * d ** 3 + alpha * d * np.abs(d)
    a = np.zeros(n)
    np.add.at(a, i, f)
    np.add.at(a, j, -f)
    return np.concatenate([v, a])


def simulate(y0, edges, p):
    t = np.arange(201) * DT
    sol = solve_ivp(lambda _, y: field(y, edges, p["k"], p["c"], p["beta"], p["alpha"]), (0, t[-1]), y0,
                    t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T.reshape(201, 2, len(y0) // 2)


def make_split(draw: int, name: str, split: str, count: int, topology="chain", n=6, amp=0.55, params="same", cfg=None):
    code = (list(SCENARIOS) + list(OOD)).index(name) * 10 + ["train", "val", "test"].index(split)
    rng = np.random.default_rng(np.random.SeedSequence([draw, code]))
    base = cfg if cfg is not None else SCENARIOS["S1_cubic_0p75"]
    edges = graph(topology, n)
    states, truth = [], []
    for _ in range(count):
        if params == "shifted":
            p = {"k": rng.uniform(1.35, 1.65), "c": rng.uniform(0.22, 0.32), "beta": rng.uniform(0.9, 1.2), "alpha": 0.0}
        else:
            p = {"k": rng.uniform(*BASE_RANGES["k"]), "c": rng.uniform(*BASE_RANGES["c"]),
                 "beta": base["beta"] * rng.uniform(0.72, 1.28), "alpha": base["alpha"] * rng.uniform(0.72, 1.28)}
        states.append(simulate(initial_state(rng, n, amplitude=amp), edges, p))
        truth.append(p)
    return np.stack(states), edges, rng, truth


def observe(states, sigma, rng):
    """q, v, a estimates [N, T, n] from clean simulator states, as the fitting code is allowed to see them."""
    q, v = states[:, :, 0], states[:, :, 1]
    if sigma is None:
        return q.copy(), v.copy(), np.gradient(v, DT, axis=1)
    qn = q + sigma * rng.standard_normal(q.shape)
    kw = dict(window_length=11, polyorder=3, axis=1, mode="interp")
    return (savgol_filter(qn, **kw), savgol_filter(qn, deriv=1, delta=DT, **kw), savgol_filter(qn, deriv=2, delta=DT, **kw))


# ---------------------------------------------------------------- models
def scatter(f, i, j, n):
    acc = torch.zeros(f.shape[0], n, dtype=f.dtype)
    acc.index_add_(1, i, f)
    acc.index_add_(1, j, -f)
    return acc


def edge_force(q, v, i, j, coef, net):
    d, w = q[:, j] - q[:, i], v[:, j] - v[:, i]
    f = coef[0] * d + coef[1] * w + coef[2] * d ** 3
    if net is not None:
        f = f + net(torch.stack([d, w], -1)).squeeze(-1)
    return f


def rollout(q0, v0, steps, edges, coef, net):
    i, j = (torch.as_tensor(edges[:, 0]), torch.as_tensor(edges[:, 1]))
    n = q0.shape[1]
    acc = lambda q, v: scatter(edge_force(q, v, i, j, coef, net), i, j, n)
    q, v, out = q0, v0, [q0]
    with torch.no_grad():
        for _ in range(steps):
            k1q, k1v = v, acc(q, v)
            k2q, k2v = v + DT / 2 * k1v, acc(q + DT / 2 * k1q, v + DT / 2 * k1v)
            k3q, k3v = v + DT / 2 * k2v, acc(q + DT / 2 * k2q, v + DT / 2 * k2v)
            k4q, k4v = v + DT * k3v, acc(q + DT * k3q, v + DT * k3v)
            q = q + DT / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
            v = v + DT / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            out.append(q)
    return torch.stack(out, 1)


def predict(q, v, edges, coef, net, steps=max(HORIZONS)):
    out = rollout(torch.as_tensor(q[:, ORIGIN]), torch.as_tensor(v[:, ORIGIN]), steps, edges, torch.as_tensor(coef), net)
    return out.numpy()


def design(q, v, a, edges, cubic):
    i, j = edges.T
    sl = slice(5, -5)
    q, v, a = q[:, sl], v[:, sl], a[:, sl]
    d, w = q[..., j] - q[..., i], v[..., j] - v[..., i]
    cols = []
    for value in ((d, w, d ** 3) if cubic else (d, w)):
        acc = np.zeros(q.shape)
        for e, (s, t) in enumerate(edges):
            acc[..., s] += value[..., e]
            acc[..., t] -= value[..., e]
        cols.append(acc.reshape(-1))
    return np.stack(cols, 1), a.reshape(-1)


def val_mse(pred, ref):
    return float(np.mean((pred[:, 50] - ref[:, ORIGIN + 50]) ** 2))


def fit_ridge(train, val, edges, cubic):
    x, y = design(*train, edges, cubic)
    rows = []
    for ridge in PROTOCOL["ridge_grid"]:
        beta = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
        coef = np.clip(beta, *PROTOCOL["coefficient_clip"]).tolist()
        coef = coef + [0.0] * (3 - len(coef))
        err = val_mse(predict(val[0], val[1], edges, coef, None, 50), val[0])
        rows.append({"ridge": ridge, "coefficients": coef, "val_position_mse_50": err if np.isfinite(err) else CAP})
    return min(rows, key=lambda r: r["val_position_mse_50"]), rows


def make_net():
    net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)).double()
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def fit_residual(train, val, edges, coef, seed):
    torch.manual_seed(seed)
    net = make_net()
    assert sum(p.numel() for p in net.parameters()) == PROTOCOL["residual"]["parameters"]
    i, j = torch.as_tensor(edges[:, 0]), torch.as_tensor(edges[:, 1])
    q, v, a = (torch.as_tensor(x[:, 5:-5].reshape(-1, x.shape[-1])) for x in train)
    c = torch.as_tensor(coef)
    target = a - scatter(edge_force(q, v, i, j, c, None), i, j, q.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-5)
    best, trace = (val_mse(predict(val[0], val[1], edges, coef, net, 50), val[0]), 0, None), []
    best = (best[0], 0, {k: t.clone() for k, t in net.state_dict().items()})
    trace.append({"update": 0, "val_position_mse_50": best[0]})
    for step in range(1, PROTOCOL["residual"]["updates"] + 1):
        opt.zero_grad()
        pred = scatter(net(torch.stack([q[:, j] - q[:, i], v[:, j] - v[:, i]], -1)).squeeze(-1), i, j, q.shape[1])
        loss = torch.mean((pred - target) ** 2)
        loss.backward()
        opt.step()
        if step % PROTOCOL["residual"]["checkpoints_every"] == 0:
            err = val_mse(predict(val[0], val[1], edges, coef, net, 50), val[0])
            err = err if np.isfinite(err) else CAP
            trace.append({"update": step, "val_position_mse_50": err, "train_loss": float(loss.detach())})
            if err < best[0]:
                best = (err, step, {k: t.clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best[2])
    return net.eval(), {"selected_update": best[1], "trace": trace}


# ---------------------------------------------------------------- run
def score(pred, truth_q):
    out, failed = {}, False
    for h in HORIZONS:
        e = pred[:, h] - truth_q[:, ORIGIN + h]
        r = float(np.sqrt(np.mean(e ** 2)))
        if not np.isfinite(r) or r > CAP:
            failed, r = True, CAP
        out[str(h)] = r
    return out, failed


def run_draw(root: Path, draw: int) -> None:
    torch.set_num_threads(1)
    out = root / "draws" / str(draw)
    if (out / "RESULTS.json").exists():
        return
    rows, fits, failures = [], {}, []
    cells = {}
    for si, (name, cfg) in enumerate(SCENARIOS.items()):
        data = {}
        for split, count in COUNTS.items():
            states, edges, rng, _ = make_split(draw, name, split, count, amp=cfg["amp"], cfg=cfg)
            data[split] = (states, observe(states, cfg["sigma"], rng))
        train, val = data["train"][1], data["val"][1]
        base = {}
        for m, cubic in (("lin", False), ("cf", True)):
            chosen, cand = fit_ridge(train, val, edges, cubic)
            base[m] = chosen["coefficients"]
            fits[f"{name}/{m}"] = {"chosen": chosen, "candidates": cand}
        models = {"lin": (base["lin"], None), "cf": (base["cf"], None)}
        for m in ("lin", "cf"):
            net, info = fit_residual(train, val, edges, base[m], seed=draw * 100 + si * 10 + (0 if m == "lin" else 1))
            models["hyb_" + m] = (base[m], net)
            fits[f"{name}/hyb_{m}"] = info
        evals = {name: (data["test"][0], data["test"][1], edges)}
        if name == "S1_cubic_0p75":
            for oname, o in OOD.items():
                st, ed, rng, _ = make_split(draw, oname, "test", COUNTS["test"], o["topology"], o["n"], o["amp"], o["params"])
                evals[oname] = (st, observe(st, cfg["sigma"], rng), ed)
        for cell, (states, obs, ed) in evals.items():
            preds = {}
            for m, (coef, net) in models.items():
                pred = predict(obs[0], obs[1], ed, coef, net)
                scores, failed = score(pred, states[:, :, 0])
                if failed:
                    failures.append({"draw": draw, "cell": cell, "method": m, "reason": "non-finite or exploding rollout, RMSE capped"})
                rows.append({"draw": draw, "cell": cell, "method": m, "rmse": scores})
                preds[m] = pred.astype(np.float32)
            p = out / "predictions" / f"{cell}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, reference=states[:, ORIGIN:, 0].astype(np.float32), **preds)
    for r in rows:  # score from the float32 arrays that are stored, so verification recomputes exactly
        with np.load(out / "predictions" / f"{r['cell']}.npz") as z:
            r["rmse"], _ = score(z[r["method"]].astype(np.float64), np.concatenate([np.zeros((z["reference"].shape[0], ORIGIN, z["reference"].shape[2])), z["reference"].astype(np.float64)], 1))
    frozen(out / "FITS.json", fits)
    frozen(out / "RESULTS.json", {"draw": draw, "protocol_sha256": sha(PROTOCOL), "rows": rows, "failures": failures})


def analyse(root: Path, results: list) -> dict:
    rows = [r for x in results for r in x["rows"]]
    failures = [f for x in results for f in x["failures"]]

    def vec(cell, h, m):
        return np.array([next(r["rmse"][str(h)] for r in x["rows"] if r["cell"] == cell and r["method"] == m) for x in results])
    cells = sorted({(r["cell"], h) for r in rows for h in HORIZONS})
    table = {}
    for cell, h in cells:
        v = {m: vec(cell, h, m) for m in METHODS}
        entry = {m + "_mean": float(v[m].mean()) for m in METHODS}
        for a, b in (("hyb_lin", "lin"), ("hyb_cf", "cf"), ("cf", "lin"), ("hyb_lin", "cf")):
            d = v[a] - v[b]
            entry[f"{a}_minus_{b}"] = {"mean_difference": float(d.mean()), "draws_first_better": int(np.sum(d < 0)),
                                       "draws_tied": int(np.sum(d == 0)), "signflip_p": exact_p(d), "per_draw": d.tolist(),
                                       "relative_mean_change": float(d.mean() / v[b].mean())}
        table[f"{cell}@{h}"] = entry
    primary = []
    for cell, h in PRIMARY:
        for a, b in (("hyb_lin", "lin"), ("hyb_cf", "cf")):
            e = table[f"{cell}@{h}"][f"{a}_minus_{b}"]
            primary.append({"cell": cell, "horizon": h, "test": f"{a}_minus_{b}", "p": e["signflip_p"],
                            "mean_difference": e["mean_difference"], "residual_better_draws": e["draws_first_better"]})
    order = sorted(range(len(primary)), key=lambda i: primary[i]["p"])
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, primary[idx]["p"] * (len(primary) - rank)))
        primary[idx]["holm_adjusted_p"] = running
        primary[idx]["holm_significant_at_0.05"] = running < 0.05
    sel = {}
    for x in results:
        draw = x["draw"]
        fits = json.loads((root / "draws" / str(draw) / "FITS.json").read_text())
        for k, v in fits.items():
            if "selected_update" in v:
                sel.setdefault(k, []).append(v["selected_update"])
    report = {"protocol": PROTOCOL["id"], "protocol_sha256": sha(PROTOCOL), "draws": len(results), "evaluation_records": len(rows),
              "failures": failures, "by_cell": table, "primary_tests": primary,
              "residual_selected_update_counts": {k: {str(u): v.count(u) for u in sorted(set(v))} for k, v in sel.items()},
              "limitations": PROTOCOL["claim_limits"]}
    frozen(root / "ANALYSIS.json", report)
    return report


def load_results(root: Path):
    return [json.loads((root / "draws" / str(d) / "RESULTS.json").read_text()) for d in PROTOCOL["draws"]]


def preregister(root: Path) -> None:
    root = Path(root)
    if (root / "draws").exists():
        raise ValueError("draw outputs already exist: registration must precede every draw")
    frozen(root / "FROZEN_PROTOCOL.json", PROTOCOL)
    reg = {"protocol": PROTOCOL, "protocol_sha256": sha(PROTOCOL), "module_sha256_at_registration": digest(Path(__file__)),
           "registered_unix": time.time(), "written_before_any_phase20_draw": True,
           "deviation_policy": "any change to this module after registration must be listed in DEVIATIONS.md with its reason"}
    frozen(root / "PREREGISTRATION.json", reg)


def inventory(root: Path):
    return [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "EVIDENCE_MANIFEST.json"]


def seal(root: Path) -> None:
    path = root / "EVIDENCE_MANIFEST.json"
    if path.exists():
        raise ValueError("manifest already frozen")
    path.write_text(json.dumps({"protocol": PROTOCOL["id"], "artifacts": inventory(root)}, indent=2))


def verify(root: Path) -> dict:
    root = Path(root)
    record = json.loads((root / "EVIDENCE_MANIFEST.json").read_text())
    if record["protocol"] != PROTOCOL["id"] or record["artifacts"] != inventory(root):
        raise ValueError("artifact integrity mismatch")
    results = load_results(root)
    worst = 0.0
    for x in results:
        if x["protocol_sha256"] != sha(PROTOCOL):
            raise ValueError("draw ran under a different protocol")
        for r in x["rows"]:
            with np.load(root / "draws" / str(x["draw"]) / "predictions" / f"{r['cell']}.npz") as z:
                ref = np.concatenate([np.zeros((z["reference"].shape[0], ORIGIN, z["reference"].shape[2])), z["reference"].astype(np.float64)], 1)
                again, _ = score(z[r["method"]].astype(np.float64), ref)
            worst = max(worst, max(abs(again[h] - r["rmse"][h]) for h in again))
    if worst > 1e-9:
        raise ValueError(f"RMSE does not recompute: {worst}")
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "draws").symlink_to(root / "draws")
        fresh = analyse(tmp, results)
    if fresh != json.loads((root / "ANALYSIS.json").read_text()):
        raise ValueError("analysis does not recompute")
    return {"verified": True, "artifacts": len(record["artifacts"]), "max_rmse_recompute_error": worst}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preregister", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=150)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--draws", type=int, nargs="*", help="subset of draws to run (parallel workers); pilots use a draw outside the protocol")
    a = ap.parse_args()
    if a.preregister:
        preregister(a.out); print("registered", sha(PROTOCOL))
    elif a.run:
        t0 = time.time()
        for d in (a.draws or PROTOCOL["draws"]):
            if (a.out / "draws" / str(d) / "RESULTS.json").exists():
                continue
            if time.time() - t0 > a.max_seconds:
                print("time budget reached, rerun to continue"); break
            run_draw(a.out, d); print("draw", d, f"{time.time() - t0:.0f}s", flush=True)
        done = sum((a.out / "draws" / str(d) / "RESULTS.json").exists() for d in PROTOCOL["draws"])
        print(f"{done}/{len(PROTOCOL['draws'])} draws complete")
    elif a.analyse:
        print(json.dumps(analyse(a.out, load_results(a.out))["primary_tests"], indent=1))
    elif a.seal:
        seal(a.out); print("sealed")
    elif a.verify:
        print(json.dumps(verify(a.out), indent=2))
