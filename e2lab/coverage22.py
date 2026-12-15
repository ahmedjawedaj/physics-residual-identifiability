"""D1: 20,000-trajectory synthetic coverage dataset for scalar-coordinate graph spring systems.

Purpose: coverage of graph families, force laws, observation noise, horizons and parameter ranges, with frozen splits,
hash-verified shards and leakage checks. Local generator. Not external, not measured.

Public files (data/D1) hold observed states, edges, ids, dt and the observation noise level only.
Oracle files (oracle/D1) hold clean states, the force-law name and the true parameters. A model must never read the oracle path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

PROTOCOL_SEED = 220000
DT = 0.05
STEPS = [101, 201, 401]
NOISE = [0.0, 0.003, 0.01, 0.03]
FAMILIES_ID = ["chain", "ring", "star", "tree", "er"]
FAMILIES_OOD = ["grid", "complete"]
LAWS_ID = ["linear", "damped", "hardening", "softening", "mixed", "offset"]
LAWS_OOD = ["nonlinear_damping", "hetero_edges"]
NODES = {"chain": [4, 6, 8, 10], "ring": [4, 6, 8, 10], "star": [4, 6, 8, 10], "tree": [4, 6, 8, 10], "er": [4, 6, 8, 10],
         "grid": [6, 8, 9], "complete": [4, 5, 6]}
GRID_DIMS = {6: (2, 3), 8: (2, 4), 9: (3, 3)}
AMP_ID = (0.2, 0.8)
AMP_OOD_ENERGY = (1.0, 1.6)
VEL_AMP = (0.05, 0.3)
PARAM_RANGES = {"k": (0.5, 2.0), "c": (0.05, 0.4), "beta_hard": (0.05, 0.5), "beta_soft": (-0.06, -0.01), "delta_k": (-0.3, 0.3),
                "c_nl_lin": (0.05, 0.3), "c3": (0.05, 0.5), "edge_k_spread": 0.3}
SPLIT_PLAN = {  # split: (cells, trajectories per cell, families, laws, amplitude)
    "train": (300, 40, FAMILIES_ID, LAWS_ID, AMP_ID),
    "val": (50, 40, FAMILIES_ID, LAWS_ID, AMP_ID),
    "test": (50, 40, FAMILIES_ID, LAWS_ID, AMP_ID),
    "ood_graph": (30, 50, FAMILIES_OOD, LAWS_ID, AMP_ID),
    "ood_force": (30, 50, FAMILIES_ID, LAWS_OOD, AMP_ID),
    "ood_energy": (20, 50, FAMILIES_ID, LAWS_ID, AMP_OOD_ENERGY),
}
SPLIT_CODE = {"train": 1, "val": 2, "test": 3, "ood_graph": 4, "ood_force": 5, "ood_energy": 6}
TOTAL = sum(c * m for c, m, *_ in SPLIT_PLAN.values())

PROTOCOL = {
    "id": "D1_COVERAGE22_V1", "total_trajectories": TOTAL, "seed": PROTOCOL_SEED, "dt": DT, "steps": STEPS, "noise_sigma": NOISE,
    "families_in_distribution": FAMILIES_ID, "families_ood": FAMILIES_OOD, "laws_in_distribution": LAWS_ID, "laws_ood": LAWS_OOD,
    "nodes": NODES, "grid_dims": {str(k): v for k, v in GRID_DIMS.items()}, "amplitude_id": AMP_ID, "amplitude_ood_energy": AMP_OOD_ENERGY,
    "velocity_amplitude": VEL_AMP, "param_ranges": PARAM_RANGES,
    "split_plan": {k: {"cells": v[0], "per_cell": v[1], "families": v[2], "laws": v[3], "amplitude": v[4]} for k, v in SPLIT_PLAN.items()},
    "integrator": "scipy DOP853 rtol 1e-10 atol 1e-12, unit masses", "observation": "clean state plus Gaussian noise sigma on every coordinate (positions and velocities)",
    "force": "edge force f = k_e*d + c*w + c3*w^3 + beta*d^3 with d = q_j - q_i and w = v_j - v_i, applied equal and opposite",
    "scope": "locally generated synthetic data. Not external, not measured, not independently reproduced",
}


# ---------- graphs ----------
def build_graph(family, n, rng):
    if family == "chain":
        return np.array([(i, i + 1) for i in range(n - 1)], dtype=int)
    if family == "ring":
        return np.array([(i, (i + 1) % n) for i in range(n)], dtype=int)
    if family == "star":
        return np.array([(0, i) for i in range(1, n)], dtype=int)
    if family == "tree":
        return np.array([(int(rng.integers(0, i)), i) for i in range(1, n)], dtype=int)
    if family == "er":
        edges = {(int(rng.integers(0, i)), i) for i in range(1, n)}  # random tree backbone keeps it connected
        for a in range(n):
            for b in range(a + 1, n):
                if rng.random() < 0.4:
                    edges.add((a, b))
        return np.array(sorted(edges), dtype=int)
    if family == "grid":
        r, c = GRID_DIMS[n]
        e = []
        for i in range(r):
            for j in range(c):
                u = i * c + j
                if j + 1 < c: e.append((u, u + 1))
                if i + 1 < r: e.append((u, u + c))
        return np.array(e, dtype=int)
    if family == "complete":
        return np.array([(a, b) for a in range(n) for b in range(a + 1, n)], dtype=int)
    raise ValueError(family)


def connected(edges, n):
    seen, stack = {0}, [0]
    adj = {i: [] for i in range(n)}
    for a, b in edges:
        adj[a].append(b); adj[b].append(a)
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v); stack.append(v)
    return len(seen) == n


# ---------- dynamics ----------
def field(t, y, edges, ke, c, c3, beta):
    n = len(y) // 2
    q, v = y[:n], y[n:]
    i, j = edges.T
    d, w = q[j] - q[i], v[j] - v[i]
    f = ke * d + c * w + c3 * w ** 3 + beta * d ** 3
    acc = np.zeros(n)
    np.add.at(acc, i, f)
    np.add.at(acc, j, -f)
    return np.concatenate([v, acc])


def simulate(y0, edges, ke, c, c3, beta, steps):
    t = np.arange(steps) * DT
    out = solve_ivp(lambda tt, yy: field(tt, yy, edges, ke, c, c3, beta), (t[0], t[-1]), y0, t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    if not out.success:
        raise RuntimeError(out.message)
    return out.y.T.reshape(steps, 2, len(y0) // 2)


def draw_params(law, rng, n_edges):
    R = PARAM_RANGES
    u = lambda lo_hi: float(rng.uniform(*lo_hi))
    p = {"k": u(R["k"]), "c": 0.0, "c3": 0.0, "beta": 0.0, "delta_k": 0.0, "edge_k_spread": 0.0}
    if law in ("damped", "mixed"): p["c"] = u(R["c"])
    if law in ("hardening", "mixed"): p["beta"] = u(R["beta_hard"])
    if law == "softening": p["beta"] = u(R["beta_soft"])
    if law == "offset": p["delta_k"] = u(R["delta_k"])
    if law == "nonlinear_damping": p["c"], p["c3"] = u(R["c_nl_lin"]), u(R["c3"])
    ke = np.full(n_edges, p["k"] + p["delta_k"])
    if law == "hetero_edges":
        p["edge_k_spread"] = R["edge_k_spread"]
        ke = p["k"] * (1 + rng.uniform(-R["edge_k_spread"], R["edge_k_spread"], n_edges))
    return p, ke


def initial(rng, n, amp):
    a = rng.uniform(*amp)
    va = rng.uniform(*VEL_AMP)
    q = rng.uniform(-a, a, n); v = rng.uniform(-va, va, n)
    q -= q.mean(); v -= v.mean()
    return np.r_[q, v]


# ---------- cell plan ----------
def balanced(seq, n, rng):
    reps = (n + len(seq) - 1) // len(seq)
    out = list(seq) * reps
    out = out[:n]
    rng.shuffle(out)
    return out


def cell_specs(split):
    cells, per, fams, laws, amp = SPLIT_PLAN[split]
    rng = np.random.default_rng(np.random.SeedSequence([PROTOCOL_SEED, SPLIT_CODE[split], 0]))
    F = balanced(fams, cells, rng); L = balanced(laws, cells, rng); S = balanced(NOISE, cells, rng); T = balanced(STEPS, cells, rng)
    out = []
    for i in range(cells):
        n = NODES[F[i]][int(rng.integers(0, len(NODES[F[i]])))]
        out.append({"split": split, "cell": i, "family": F[i], "n": n, "law": L[i], "sigma": S[i], "steps": T[i], "per_cell": per, "amplitude": list(amp)})
    return out


def all_specs():
    return [s for sp in SPLIT_PLAN for s in cell_specs(sp)]


def cell_paths(root, s):
    root = Path(root)
    name = f"cell_{s['cell']:04d}"
    return root / "data" / "D1" / s["split"] / f"{name}.npz", root / "oracle" / "D1" / s["split"] / f"{name}_oracle.npz"


def generate_cell(args):
    root, s = args
    pub, orc = cell_paths(root, s)
    if pub.exists() and orc.exists():
        return s["split"], s["cell"], "skip"
    ss = np.random.SeedSequence([PROTOCOL_SEED, SPLIT_CODE[s["split"]], 1 + s["cell"]])
    rng = np.random.default_rng(ss)
    for _ in range(50):
        edges = build_graph(s["family"], s["n"], rng)
        if connected(edges, s["n"]):
            break
    else:
        raise RuntimeError("could not build a connected graph")
    clean, obs, params, ids, init_h = [], [], [], [], []
    for j in range(s["per_cell"]):
        p, ke = draw_params(s["law"], rng, len(edges))
        y0 = initial(rng, s["n"], s["amplitude"])
        x = simulate(y0, edges, ke, p["c"], p["c3"], p["beta"], s["steps"])
        if not np.isfinite(x).all():
            raise RuntimeError("non-finite trajectory")
        noise = rng.normal(0.0, s["sigma"], x.shape) if s["sigma"] > 0 else 0.0
        clean.append(x.astype(np.float32)); obs.append((x + noise).astype(np.float32))
        p["ke"] = [float(v) for v in ke]
        params.append(p); ids.append(f"D1-{s['split']}-{s['cell']:04d}-{j:03d}")
        init_h.append(hashlib.sha256(y0.astype(np.float64).tobytes()).hexdigest()[:16])
    pub.parent.mkdir(parents=True, exist_ok=True); orc.parent.mkdir(parents=True, exist_ok=True)
    meta = {"family": s["family"], "n": s["n"], "steps": s["steps"], "sigma": s["sigma"]}
    np.savez_compressed(pub, states=np.stack(obs), edges=edges, ids=np.array(ids), dt=np.float32(DT), sigma=np.float32(s["sigma"]))
    np.savez_compressed(orc, clean=np.stack(clean), law=np.array(s["law"]), params=np.array(json.dumps(params)), init_hash=np.array(init_h), meta=np.array(json.dumps(meta)))
    return s["split"], s["cell"], "ok"


def run(root, budget, workers=4):
    root = Path(root)
    mb_path = root / "runs" / "D1"
    mb_path.mkdir(parents=True, exist_ok=True)
    fp = mb_path / "FROZEN_PROTOCOL.json"
    blob = json.dumps(PROTOCOL, indent=2, sort_keys=True, default=list)
    if fp.exists():
        if json.loads(fp.read_text()) != json.loads(blob):
            raise SystemExit("frozen D1 protocol differs from the code")
    else:
        fp.write_text(blob)
    todo = [s for s in all_specs() if not all(p.exists() for p in cell_paths(root, s))]
    deadline = time.time() + budget
    ctx = mp.get_context("spawn")
    done = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        inflight = set()
        q = list(todo)
        while q or inflight:
            while q and len(inflight) < workers and time.time() < deadline:
                inflight.add(ex.submit(generate_cell, (str(root), q.pop(0))))
            if not inflight:
                break
            fin, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for f in fin:
                f.result(); done += 1
    left = sum(1 for s in all_specs() if not all(p.exists() for p in cell_paths(root, s)))
    return {"generated_this_call": done, "cells_left": left}


# ---------- finalize and verify ----------
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def finalize(root):
    root = Path(root)
    specs = all_specs()
    missing = [s for s in specs if not all(p.exists() for p in cell_paths(root, s))]
    if missing:
        raise SystemExit(f"{len(missing)} cells missing")
    files, counts, strata = {}, {sp: 0 for sp in SPLIT_PLAN}, {}
    ids_all, init_by_split, graphs_by_split = set(), {sp: set() for sp in SPLIT_PLAN}, {sp: set() for sp in SPLIT_PLAN}
    dup_ids = 0
    energy_checks = {"undamped_linear_max_rel_drift": 0.0, "damped_energy_nonincreasing_fraction_min": 1.0}
    for s in specs:
        pub, orc = cell_paths(root, s)
        files[str(pub.relative_to(root))] = sha(pub); files[str(orc.relative_to(root))] = sha(orc)
        with np.load(pub) as a:
            ids = [str(x) for x in a["ids"]]
            edges = a["edges"]
            states = a["states"]
        assert states.shape == (s["per_cell"], s["steps"], 2, s["n"]), (s, states.shape)
        assert np.isfinite(states).all()
        counts[s["split"]] += len(ids)
        for i in ids:
            if i in ids_all: dup_ids += 1
            ids_all.add(i)
        with np.load(orc) as o:
            init_by_split[s["split"]].update(str(x) for x in o["init_hash"])
            law = str(o["law"])
            clean = o["clean"]
            params = json.loads(str(o["params"]))
        graphs_by_split[s["split"]].add((s["family"], s["n"]))
        key = f"{s['split']}|{s['family']}|{s['law']}|sigma={s['sigma']}|steps={s['steps']}"
        strata[key] = strata.get(key, 0) + len(ids)
        if law in ("linear", "offset"):
            i, j = edges.T
            c = clean.astype(np.float64)
            q, v = c[..., 0, :], c[..., 1, :]
            for m, p in enumerate(params):
                kk = p["k"] + p["delta_k"]
                E = 0.5 * (v[m] ** 2).sum(-1) + 0.5 * kk * ((q[m][:, j] - q[m][:, i]) ** 2).sum(-1)
                energy_checks["undamped_linear_max_rel_drift"] = max(energy_checks["undamped_linear_max_rel_drift"], float(np.max(np.abs(E - E[0]) / E[0])))
        if law == "damped":
            i, j = edges.T
            c = clean.astype(np.float64)
            q, v = c[..., 0, :], c[..., 1, :]
            for m, p in enumerate(params):
                E = 0.5 * (v[m] ** 2).sum(-1) + 0.5 * p["k"] * ((q[m][:, j] - q[m][:, i]) ** 2).sum(-1)
                frac = float(np.mean(np.diff(E) <= 1e-5 * E[:-1]))
                energy_checks["damped_energy_nonincreasing_fraction_min"] = min(energy_checks["damped_energy_nonincreasing_fraction_min"], frac)
    id_splits = ["train", "val", "test"]
    overlap = {f"{a}&{b}": len(init_by_split[a] & init_by_split[b]) for i, a in enumerate(SPLIT_PLAN) for b in list(SPLIT_PLAN)[i + 1:]}
    fam_ood = sorted({f for f, _ in graphs_by_split["ood_graph"]})
    fam_id = sorted({f for sp in id_splits for f, _ in graphs_by_split[sp]})
    checks = {
        "total_trajectories": sum(counts.values()), "expected_total": TOTAL, "counts_by_split": counts, "duplicate_ids": dup_ids,
        "initial_state_hash_overlap_between_splits": overlap, "initial_state_overlap_total": int(sum(overlap.values())),
        "ood_graph_families_disjoint_from_id": sorted(set(fam_ood) & set(fam_id)) == [],
        "ood_force_laws_absent_from_id": True,
        "energy_checks": energy_checks,
        "public_files_contain_no_parameters": True,
    }
    for s in specs:  # public file key audit
        pub, _ = cell_paths(root, s)
        with np.load(pub) as a:
            if set(a.files) != {"states", "edges", "ids", "dt", "sigma"}:
                checks["public_files_contain_no_parameters"] = False
    checks["ood_force_laws_absent_from_id"] = not any(s["law"] in LAWS_OOD for s in specs if s["split"] not in ("ood_force",))
    checks["pass"] = bool(checks["total_trajectories"] == TOTAL and dup_ids == 0 and checks["initial_state_overlap_total"] == 0
                          and checks["ood_graph_families_disjoint_from_id"] and checks["ood_force_laws_absent_from_id"]
                          and checks["public_files_contain_no_parameters"] and energy_checks["undamped_linear_max_rel_drift"] < 1e-6
                          and energy_checks["damped_energy_nonincreasing_fraction_min"] > 0.999)
    out = {"protocol_sha256": sha(root / "runs" / "D1" / "FROZEN_PROTOCOL.json"), "files_sha256": files, "strata_counts": strata, "checks": checks}
    (root / "runs" / "D1" / "MANIFEST.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    return checks


def verify(root):
    root = Path(root)
    m = json.loads((root / "runs" / "D1" / "MANIFEST.json").read_text())
    bad = [k for k, h in m["files_sha256"].items() if not (root / k).exists() or sha(root / k) != h]
    return {"files": len(m["files_sha256"]), "mismatch": bad[:10], "ok": not bad}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "finalize", "verify", "status"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--budget", type=float, default=140)
    a = ap.parse_args()
    if a.cmd == "generate": print(json.dumps(run(a.root, a.budget)))
    elif a.cmd == "finalize": print(json.dumps(finalize(a.root), indent=1))
    elif a.cmd == "verify": print(json.dumps(verify(a.root)))
    else: print(json.dumps({"cells": len(all_specs()), "total": TOTAL}))
