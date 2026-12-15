"""Phase 21 evaluation. Runs only after every training job has finished and the selection is frozen.

Test, OOD and stress data are read here for the first time. Perturbations (initial-state noise, noisy position frames,
masses, long trajectories) are generated once per (draw, regime) from their own seed streams and stored, so every
model sees identical perturbed inputs and paired comparisons are valid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import numpy as np

from . import matched_budget21 as mb
from .physics import REGIMES, graph, initial_state, energy

H = (10, 50, 100, 200)
LONG_H = (200, 400, 600)
SAVE_STEPS = (10, 50, 200)
CAP = 10.0
FAIL_T = 0.10
SETS_FULL = ["val", "test", "ood_energy", "ood_size", "ood_topology"]
SETS_OOD = ["test", "ood_energy", "ood_size", "ood_topology"]
SETS_MIN = ["test"]
STRESS = ["init_noise_0.01", "init_noise_0.03", "velocity_from_positions", "heterogeneous_mass", "long_horizon_600"]

EVAL_DEFINITIONS = {
    "id": "MATCHED_BUDGET21_EVAL_DEFINITIONS_V1",
    "written": "after all training finished and selection was frozen, before any test, OOD or stress data were read",
    "position_rmse": "per trajectory sqrt(mean over nodes of squared position error at step h). Set value = sqrt(mean over trajectories of that square). Non-finite is recorded as the cap 10.0",
    "failure": "trajectory position RMSE at step 200 above 0.10, or non-finite. Long horizon uses step 600",
    "init_noise_s": "Gaussian noise sigma s added to every coordinate of the step-0 state before rollout. Truth unchanged. s in 0.01 and 0.03",
    "velocity_from_positions": "step-0 velocity replaced by the one-sided second-order finite difference (-3 q0 + 4 q1 - q2) / (2 dt) of the first three position frames, each carrying Gaussian noise sigma 0.003. Step-0 position is the noisy frame 0",
    "heterogeneous_mass": "40 chain trajectories with node masses uniform 0.7 to 1.3 and the regime's true force law. Models assume unit masses",
    "long_horizon_600": "40 chain trajectories of 601 steps, same dt, regime's true force law, nominal parameters",
    "effective_coefficients": "k_eff = f(0.02, 0)/0.02 and c_eff = f(0, 0.02)/0.02 for the model's total edge force f(d, w). True k_eff is k+delta_k, true c_eff is c",
    "energy": "regime energy with true parameters on predicted test trajectories. Drift is mean |E(200)-E(0)|/E(0). Violation counts steps where energy rises by more than 1e-6 relative, reported for R1 only",
    "calibration": "5-seed ensemble mean and std per coordinate at steps 10, 50, 200. Gaussian intervals. Conformal factor from the val split to reach 90 percent coverage",
}


def sets_for(level):
    return {"full": SETS_FULL, "ood": SETS_OOD, "min": SETS_MIN}[level]


def read_set(draw_root, regime, split):
    with np.load(draw_root / "data" / f"{regime}_{split}.npz") as f:
        return f["states"].astype(np.float32), f["edges"].astype(np.int64), float(f["dt"])


def stress_dir(root, draw):
    return mb.phase_root(root) / "draws" / str(draw) / "stress"


def _field_mass(y, edges, p, m):
    n = len(y) // 2
    q, v = y[:n], y[n:]
    i, j = edges.T
    d, w = q[j] - q[i], v[j] - v[i]
    f = (p["k"] + p["delta_k"]) * d + p["c"] * w + p["beta"] * d ** 3
    a = np.zeros(n)
    np.add.at(a, i, f)
    np.add.at(a, j, -f)
    return np.concatenate([v, a / m])


def _sim(y0, edges, p, m, steps, dt):
    from scipy.integrate import solve_ivp
    t = np.arange(steps) * dt
    sol = solve_ivp(lambda _, y: _field_mass(y, edges, p, m), (0, t[-1]), y0, t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T.reshape(steps, 2, len(y0) // 2)


def prepare_task(args):
    root, draw, regime = args
    out = stress_dir(root, draw)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{regime}_stress.npz"
    if f.exists():
        return (draw, regime), "exists"
    ridx = REGIMES_LIST.index(regime)
    p = dict(REGIMES[regime])
    edges = graph("chain", 6)
    dt = 10.0 / 200
    base = np.random.SeedSequence([draw, 9000, ridx])
    r_noise, r_mass, r_long = [np.random.default_rng(s) for s in base.spawn(3)]
    test, _, _ = read_set(mb.phase_root(root) / "draws" / str(draw), regime, "test")
    n_t = len(test)
    noise = {"n01": r_noise.normal(0, 0.01, (n_t, 2, 6)).astype(np.float32),
             "n03": r_noise.normal(0, 0.03, (n_t, 2, 6)).astype(np.float32),
             "posframes": r_noise.normal(0, 0.003, (n_t, 3, 6)).astype(np.float32)}
    mass_states, masses = [], []
    for _ in range(40):
        m = r_mass.uniform(0.7, 1.3, 6)
        mass_states.append(_sim(initial_state(r_mass, 6, 0.55, 0.2), edges, p, m, 201, dt))
        masses.append(m)
    long_states = [_sim(initial_state(r_long, 6, 0.55, 0.2), edges, p, np.ones(6), 601, dt) for _ in range(40)]
    np.savez_compressed(f, **noise, mass_states=np.asarray(mass_states, np.float32), masses=np.asarray(masses, np.float32),
                        long_states=np.asarray(long_states, np.float32))
    return (draw, regime), "made"


REGIMES_LIST = list(REGIMES)


def traj_rmse(pred, truth, h, comp=0):
    err = pred[:, h, comp] - truth[:, h, comp]
    v = np.sqrt(np.mean(err ** 2, axis=-1))
    return np.where(np.isfinite(v), np.minimum(v, CAP), CAP)


def pooled(v):
    return float(np.sqrt(np.mean(np.asarray(v) ** 2)))


def roll(model, x0, edges, dt, steps):
    import torch
    from .models import rollout
    with torch.no_grad():
        return rollout(model, torch.from_numpy(np.ascontiguousarray(x0, dtype=np.float32)), torch.from_numpy(edges), dt, steps).numpy()


def summarize(pred, truth, horizons):
    rec = {"pos_rmse": {}, "vel_rmse": {}}
    traj = {}
    for h in horizons:
        pq = traj_rmse(pred, truth, h, 0)
        pv = traj_rmse(pred, truth, h, 1)
        rec["pos_rmse"][str(h)] = pooled(pq)
        rec["vel_rmse"][str(h)] = pooled(pv)
        traj[h] = pq
    last = horizons[-1]
    rec["failure_rate"] = float(np.mean(traj[last] > FAIL_T))
    rec["n"] = int(len(pred))
    return rec, np.stack([traj[h] for h in horizons], axis=1)


def effective(model):
    import torch
    with torch.no_grad():
        e = torch.tensor([0.02])
        z = torch.tensor([0.0])
        k_part = model.k if model.k is not None else torch.tensor(0.0)
        res = (lambda d, w: model.residual(d, w)) if hasattr(model, "residual") else (lambda d, w: torch.zeros_like(d))
        f_d = k_part * e + res(e, z)
        f_w = k_part * z + res(z, e)
        return {"k_eff": float(f_d / 0.02), "c_eff": float(f_w / 0.02)}


def load_model(path):
    import torch
    from .models import GraphDynamics
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = GraphDynamics(ck["variant"], hidden=ck["hidden"])
    m.load_state_dict(ck["weights"])
    m.eval()
    return m


def eval_run(model, regime, draw_root, stress, sets, level, truth_cache, with_arrays):
    rec = {"sets": {}}
    arrays = {}
    p = REGIMES[regime]
    for S in sets:
        truth, edges, dt = truth_cache[S]
        pred = roll(model, truth[:, 0], edges, dt, 200)
        r, trajs = summarize(pred, truth, H)
        if S == "test":
            e_true = energy(truth[:, :201], edges, k=p["k"], beta=p["beta"], delta_k=p["delta_k"])
            e_pred = energy(pred, edges, k=p["k"], beta=p["beta"], delta_k=p["delta_k"])
            ok = np.isfinite(e_pred).all(axis=1)
            drift = np.abs(e_pred[:, -1] - e_pred[:, 0]) / np.maximum(np.abs(e_pred[:, 0]), 1e-9)
            rec["energy"] = {"relative_drift_200_mean": float(np.mean(np.where(ok, drift, CAP))),
                             "true_relative_drift_200_mean": float(np.mean(np.abs(e_true[:, -1] - e_true[:, 0]) / np.abs(e_true[:, 0])))}
            if regime == "R1":
                up = (np.diff(e_pred, axis=1) > 1e-6 * np.abs(e_pred[:, :-1]))
                rec["energy"]["dissipation_violation_fraction"] = float(np.mean(np.where(ok[:, None], up, True)))
        rec["sets"][S] = r
        if with_arrays:
            arrays[f"pred_{S}"] = pred[:, list(SAVE_STEPS)].astype(np.float32)
            arrays[f"traj_{S}"] = trajs.astype(np.float32)
    if level == "full":
        test = truth_cache["test"][0]
        edges, dt = truth_cache["test"][1], truth_cache["test"][2]
        for name, key in (("init_noise_0.01", "n01"), ("init_noise_0.03", "n03")):
            x0 = test[:, 0] + stress[key]
            pred = roll(model, x0, edges, dt, 200)
            r, trajs = summarize(pred, test, H)
            rec["sets"][name] = r
            arrays[f"traj_{name}"] = trajs.astype(np.float32)
        q = test[:, :3, 0] + stress["posframes"]
        v0 = (-3 * q[:, 0] + 4 * q[:, 1] - q[:, 2]) / (2 * dt)
        x0 = np.stack([q[:, 0], v0], axis=1)
        pred = roll(model, x0, edges, dt, 200)
        r, trajs = summarize(pred, test, H)
        rec["sets"]["velocity_from_positions"] = r
        arrays["traj_velocity_from_positions"] = trajs.astype(np.float32)
        ms = stress["mass_states"]
        pred = roll(model, ms[:, 0], edges, dt, 200)
        r, trajs = summarize(pred, ms, H)
        rec["sets"]["heterogeneous_mass"] = r
        arrays["traj_heterogeneous_mass"] = trajs.astype(np.float32)
        ls = stress["long_states"]
        pred = roll(model, ls[:, 0], edges, dt, 600)
        r, trajs = summarize(pred, ls, LONG_H)
        rec["sets"]["long_horizon_600"] = r
        arrays["traj_long_horizon_600"] = trajs.astype(np.float32)
    rec["identification"] = effective(model)
    return rec, arrays


def eval_task(args):
    root, draw, regime, method, items = args
    root = Path(root)
    draw_root = mb.phase_root(root) / "draws" / str(draw)
    truth_cache = {S: read_set(draw_root, regime, S) for S in SETS_FULL}
    stress = dict(np.load(stress_dir(root, draw) / f"{regime}_stress.npz"))
    # keep only the first 3 frames needed for velocity estimation from the test truth (already in test truth)
    n_done = 0
    for jid_, level, spec in items:
        jd = mb.phase_root(root) / "models" / str(draw) / jid_
        if (jd / "eval.json").exists():
            continue
        model = load_model(jd / "model.pt")
        rec, arrays = eval_run(model, regime, draw_root, stress, sets_for("full" if level == "full" else level) if level != "full" else SETS_FULL,
                               level, truth_cache, with_arrays=(level == "full"))
        rec.update({"job": jid_, "spec": spec, "level": level})
        if arrays:
            np.savez_compressed(jd / "arrays.npz", **arrays)
        (jd / "eval.json").write_text(json.dumps(rec))
        n_done += 1
    return (draw, regime, method), "ok"


def plan_items(root):
    levels = {}
    order = {"min": 0, "ood": 1, "full": 2}

    def mark(specs, lvl):
        for s in specs:
            j = mb.jid(s)
            cur = levels.get(j)
            if cur is None or order[lvl] > order[cur[0]]:
                levels[j] = (lvl, s)
    mark(mb.final_specs(root), "full")
    mark(mb.default_specs(), "ood")
    mark(mb.ablation_specs(), "min")
    groups = {}
    for j, (lvl, s) in levels.items():
        groups.setdefault((s["draw"], s["regime"], s["method"]), []).append((j, lvl, s))
    return groups


def training_complete(root):
    st = mb.status(root)
    return all(st[a]["done"] + st[a]["failed"] == st[a]["unique_jobs"] and st[a]["unique_jobs"] > 0 for a in ("tune", "final", "default", "ablation"))


def run(root, budget, workers=4):
    root = Path(root)
    if not training_complete(root):
        raise SystemExit("training is not complete: " + json.dumps(mb.status(root)))
    mb.frozen(mb.phase_root(root) / "EVAL_DEFINITIONS.json", EVAL_DEFINITIONS)
    # sealed data must be unchanged since generation
    for d in mb.DRAWS:
        rec = json.loads((mb.phase_root(root) / "draws" / str(d) / "data_files_sha256.json").read_text())
        for name, h in rec.items():
            now = hashlib.sha256((mb.phase_root(root) / "draws" / str(d) / "data" / name).read_bytes()).hexdigest()
            if now != h:
                raise SystemExit(f"data file changed since generation: draw {d} {name}")
    deadline = time.time() + budget
    ctx = mp.get_context("spawn")
    prep = [(root, d, r) for d in mb.DRAWS for r in REGIMES_LIST if not (stress_dir(root, d) / f"{r}_stress.npz").exists()]
    groups = plan_items(root)
    tasks = [("p", t) for t in prep]
    pending_groups = [(k, v) for k, v in groups.items() if any(not (mb.phase_root(root) / "models" / str(k[0]) / j / "eval.json").exists() for j, _, _ in v)]
    left_prep, left_eval = len(prep), len(pending_groups)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        inflight = set()
        queue = [("p", t) for t in prep] if prep else [("e", g) for g in pending_groups]
        while queue or inflight:
            while queue and len(inflight) < workers and time.time() < deadline:
                kind, t = queue.pop(0)
                if kind == "p":
                    inflight.add(ex.submit(prepare_task, t))
                else:
                    (d, r, m), items = t
                    inflight.add(ex.submit(eval_task, (root, d, r, m, items)))
            if not inflight:
                break
            fin, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for f in fin:
                f.result()
    prep_left = sum(not (stress_dir(root, d) / f"{r}_stress.npz").exists() for d in mb.DRAWS for r in REGIMES_LIST)
    ev_left = sum(any(not (mb.phase_root(root) / "models" / str(k[0]) / j / "eval.json").exists() for j, _, _ in v) for k, v in plan_items(root).items())
    return {"prepare_left": prep_left, "eval_groups_left": ev_left}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--budget", type=float, default=135)
    a = ap.parse_args()
    print(json.dumps(run(a.root, a.budget)))
