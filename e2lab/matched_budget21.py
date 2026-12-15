"""Phase 21: matched-budget model matrix, tuning-parity selection, ablations. Synthetic data only.

Question: with the same data, optimizer, number of updates, hidden width, validation protocol and the SAME number of
validation-scored tuning candidates per method, how do M0, M1, M2, M3, M4 and the 2025 projection port (P25) compare
on forecasting and on what they imply about physical stiffness?

Rules that this module enforces in code:
  * training functions read train and validation files only (e2lab.train_fair, e2lab.train_published_projection);
  * the protocol is written once and hashed before any data are generated; a later difference raises;
  * selection of a hyperparameter configuration uses validation score only and is frozen in selection.json;
  * the evaluation module refuses to run until every training job is complete.
Everything is resumable: each job writes done.json, so a killed process loses at most the jobs in flight.
Nothing here is measured, external or independently reproduced. Original mid-project results are not touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
from pathlib import Path

DRAWS = list(range(301000, 301010))
REGIMES = ["R0", "R1", "R2", "R3"]
METHODS = ["M0", "M1", "M2", "M3", "M4", "P25"]
LR_GRID = [0.004, 0.008, 0.012, 0.024]
PEN_GRID = [0.003, 0.01, 0.03, 0.1]
BASE = {"lr": 0.012, "penalty": 0.0, "hidden": 16, "iterations": 180, "horizon": 5, "batch": 32}
DEFAULT_PENALTY = 0.01
FINAL_SEEDS = [11, 22, 33, 44, 55]
DEFAULT_SEEDS = [11, 22, 33]
TUNE_SEED = 11
# ---- Amendment A1 (compute), see AMENDMENT_A1 below. The base PROTOCOL above is unchanged.
TUNE_REGIMES = ["R1", "R2"]
CORE_SEEDS = [11, 22, 33]
EXTRA_SEEDS = [44, 55]
EXTRA_METHODS = ["M2", "M4", "P25"]
A1_DEFAULT_SEEDS_MAIN = [11, 22]
A1_ABLATION_DRAWS = DRAWS[:5]
ABLATION_REGIMES = ["R1", "R2"]
ABLATION_METHODS = ["M2", "M4", "P25"]
ABLATIONS = {"hidden": [4, 8, 32, 64], "iterations": [90, 360, 720], "horizon": [3, 10]}

PROTOCOL = {
    "id": "MATCHED_BUDGET21_V1",
    "status": "frozen before any Phase 21 data were generated",
    "scope": "synthetic scalar-coordinate spring graph, locally generated; not external, measured or independently reproduced",
    "draws": DRAWS, "regimes": REGIMES, "methods": METHODS,
    "oracle_control": "O2 = M2 with k fixed at the true 1.0. Non-deployable. Default arm only.",
    "common_budget": BASE,
    "optimizer": "Adam, gradient clip 2.0, differentiable RK4, step-0 free best-validation checkpoint selection",
    "validation": "e2lab.train_fair.multi_horizon_validation: starts 0,40,80,120, horizons 5,25,50, 8 validation trajectories",
    "tuning_parity": {
        "candidates_per_method": 4, "tuning_seed": TUNE_SEED,
        "grids": {"M0": {"lr": LR_GRID}, "M1": {"lr": LR_GRID}, "M2": {"lr": LR_GRID},
                  "M3": {"penalty": PEN_GRID}, "M4": {"penalty": PEN_GRID}, "P25": {"penalty": PEN_GRID}},
        "selection": "minimum best_validation at the tuning seed, per (draw, regime, method). Failed candidates are excluded and logged.",
        "meaning": "every method gets four validation-scored candidates over its own principal hyperparameter, so no method has a larger search than another"},
    "arms": {"tuned": {"seeds": FINAL_SEEDS, "regimes": REGIMES},
             "default": {"seeds": DEFAULT_SEEDS, "regimes": ABLATION_REGIMES,
                         "hyperparameters": "lr 0.012, penalty 0.01 for M3, M4 and P25, plus O2"},
             "ablation": {"seed": TUNE_SEED, "regimes": ABLATION_REGIMES, "methods": ABLATION_METHODS,
                          "variants": ABLATIONS, "base": "default arm, seed 11"}},
    "evaluation": {
        "splits": ["val", "test", "ood_energy", "ood_size", "ood_topology"],
        "inference_stress": ["init_noise_0.01", "init_noise_0.03", "velocity_from_positions", "heterogeneous_mass", "long_horizon_600"],
        "horizons": [10, 50, 100, 200], "long_horizons": [200, 400, 600],
        "failure_threshold_position_rmse_step200": 0.10, "rollout_cap_rmse": 10.0},
    "primary_family": {
        "tests": ["{M4-M2, P25-M2, P25-M4, M2-M0} position RMSE at step 50, test split, R1 and R2",
                  "{M4-M2, P25-M2, P25-M4} absolute error of fitted k against 1.0, R1 and R2"],
        "count": 14, "unit": "data draw (10)", "unit_value": "mean over 5 optimizer seeds of the tuned arm",
        "statistic": "exact two-sided sign-flip on 10 paired draw differences, Holm correction over the 14 tests"},
    "exploratory": "OOD splits, inference stress, R0 and R3, identification of effective coefficients, calibration, failure detection, ablations",
    "reported_regardless": ["failed or non-finite runs", "negative and null results", "every method and regime"],
    "claim_limits": "Ten synthetic data draws from one mechanism. Intervals are exploratory for any quantity outside the primary family.",
}


AMENDMENT_A1 = {
    "id": "MATCHED_BUDGET21_AMENDMENT_A1",
    "written": "2026-12-08, after 92 tuning jobs had finished and before any selection, final-arm training, test, OOD or stress data",
    "reason": "Measured throughput on the shared VM was about 28 jobs per minute, so the original 2,900-job plan needed about 100 minutes of wall time. "
              "The cut keeps every primary-family cell (R1 and R2, 10 draws, M0 to P25) and the full four-candidate tuning grids.",
    "changes": {
        "tuning_regimes": "R1 and R2 only (was R0 to R3). Tuning jobs already run for R0 or R3 are unused and are not selected from.",
        "final_seeds": "11, 22, 33 for every method. Seeds 44 and 55 only for M2, M4 and P25 (the five-member calibration ensembles).",
        "default_arm": "R1 and R2 at seeds 11 and 22 for all methods plus O2. R0 and R3 at seed 11 only, default hyperparameters, no tuning.",
        "ablation_arm": "first 5 of the 10 draws (exploratory).",
        "tuned_arm_meaning_for_R0_R3": "there is no tuned arm for R0 or R3. Their results are default-hyperparameter controls and exploratory.",
    },
    "unchanged": ["primary family and its 14 tests", "grids", "common budget", "validation protocol", "draw seeds", "evaluation definitions"],
}


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def frozen(path: Path, obj) -> None:
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(obj)):
            raise ValueError(f"frozen file differs from the code: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2, sort_keys=True))


def phase_root(root) -> Path:
    return Path(root) / "runs" / "phase21"


def spec(draw, regime, method, seed, **hp):
    full = {**BASE, **hp}
    if method in ("M0", "M1", "M2", "O2"):
        full["penalty"] = 0.0
    return {"draw": int(draw), "regime": regime, "method": method, "seed": int(seed), "hp": full}


def jid(s) -> str:
    return sha(s)[:14]


def default_hp(method):
    return {"penalty": DEFAULT_PENALTY} if method in ("M3", "M4", "P25") else {}


def tune_specs():
    out = []
    for d in DRAWS:
        for r in TUNE_REGIMES:
            for m in METHODS:
                grid = PROTOCOL["tuning_parity"]["grids"][m]
                for key, vals in grid.items():
                    for v in vals:
                        out.append(spec(d, r, m, TUNE_SEED, **({key: v} if key == "lr" else {"penalty": v})))
    return out


def default_specs():
    out = []
    for d in DRAWS:
        for r in ABLATION_REGIMES:
            for m in METHODS + ["O2"]:
                for s in A1_DEFAULT_SEEDS_MAIN:
                    out.append(spec(d, r, m, s, **default_hp(m)))
        for r in ("R0", "R3"):  # controls at default hyperparameters only
            for m in METHODS:
                out.append(spec(d, r, m, TUNE_SEED, **default_hp(m)))
    return out


def ablation_specs():
    out = []
    for d in A1_ABLATION_DRAWS:
        for r in ABLATION_REGIMES:
            for m in ABLATION_METHODS:
                for key, vals in ABLATIONS.items():
                    for v in vals:
                        out.append(spec(d, r, m, TUNE_SEED, **default_hp(m), **{key: v}))
    return out


def load_selection(root):
    p = phase_root(root) / "selection.json"
    return json.loads(p.read_text()) if p.exists() else None


def final_specs(root):
    sel = load_selection(root)
    if sel is None:
        return []
    out = []
    for key, rec in sel["selected"].items():
        if rec is None:
            continue
        d, r, m = key.split("|")
        for s in CORE_SEEDS + (EXTRA_SEEDS if m in EXTRA_METHODS else []):
            out.append(spec(int(d), r, m, s, **rec["hp_override"]))
    return out


def job_dir(root, s) -> Path:
    return phase_root(root) / "models" / str(s["draw"]) / jid(s)


def is_done(root, s) -> bool:
    return (job_dir(root, s) / "done.json").exists() or (job_dir(root, s) / "failed.json").exists()


def hp_override(s):
    """Hyperparameters that differ from BASE, in a form spec() accepts."""
    return {k: v for k, v in s["hp"].items() if BASE.get(k) != v or k == "penalty"}


# ------------------------------------------------------------------ workers
def _worker(args):
    import torch
    torch.set_num_threads(1)
    root, s = args
    s_dir = job_dir(root, s)
    s_dir.mkdir(parents=True, exist_ok=True)
    draw_root = phase_root(root) / "draws" / str(s["draw"])
    hp = s["hp"]
    t0 = time.time()
    try:
        if s["method"] == "P25":
            from .train_published_projection import fit as fit_p
            model, info = fit_p(draw_root, s["regime"], seed=s["seed"], beta=hp["penalty"], iterations=hp["iterations"],
                                hidden=hp["hidden"], lr=hp["lr"], horizon=hp["horizon"], batch=hp["batch"], out=s_dir)
        else:
            from .train_fair import fit_fair
            variant = "M2" if s["method"] == "O2" else s["method"]
            model, info = fit_fair(draw_root, s["regime"], variant, seed=s["seed"], iterations=hp["iterations"],
                                   horizon=hp["horizon"], batch=hp["batch"], lr=hp["lr"], lambda_pen=hp["penalty"],
                                   hidden=hp["hidden"], fixed_k=1.0 if s["method"] == "O2" else None,
                                   eval_every=20, out=s_dir)
        done = {"spec": s, "job": jid(s), "best_validation": info["best_validation"], "best_step": info["best_step"],
                "fitted_k": info.get("fitted_k"), "parameters": int(sum(p.numel() for p in model.parameters() if True)),
                "seconds": round(time.time() - t0, 2), "model_sha256": hashlib.sha256((s_dir / "model.pt").read_bytes()).hexdigest()}
        (s_dir / "done.json").write_text(json.dumps(done, indent=2))
        return jid(s), "ok"
    except Exception as e:  # recorded, never hidden
        (s_dir / "failed.json").write_text(json.dumps({"spec": s, "job": jid(s), "error": repr(e),
                                                      "trace": traceback.format_exc()[-1500:]}, indent=2))
        return jid(s), "failed"


def _data_worker(args):
    import torch  # noqa: F401
    root, draw = args
    from .dataset import generate
    dr = phase_root(root) / "draws" / str(draw)
    if (dr / "data" / "manifest.json").exists():
        return draw, "exists"
    manifests = generate(dr, seed=draw)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((dr / "data").glob("*.npz"))}
    (dr / "data_files_sha256.json").write_text(json.dumps(files, indent=2))
    return draw, "generated"


def run_pool(fn, tasks, budget_s, workers=4):
    """Run tasks until the time budget is spent. Never starts a task after the deadline."""
    deadline = time.time() + budget_s
    pending = list(tasks)
    done = failed = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        inflight = set()
        while pending or inflight:
            while pending and len(inflight) < workers and time.time() < deadline:
                inflight.add(ex.submit(fn, pending.pop(0)))
            if not inflight:
                break
            finished, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for f in finished:
                _, status = f.result()
                failed += status == "failed"
                done += status != "failed"
            if time.time() >= deadline and not inflight:
                break
    return {"completed": done, "failed": failed, "left": len(pending)}


def arm_specs(root, arm):
    return {"tune": tune_specs, "default": default_specs, "ablation": ablation_specs,
            "final": lambda: final_specs(root)}[arm]() if arm != "final" else final_specs(root)


def unique_pending(root, specs):
    seen, out = set(), []
    for s in specs:
        j = jid(s)
        if j in seen or is_done(root, s):
            continue
        seen.add(j)
        out.append(s)
    return out


def select(root):
    """Freeze the configuration chosen per (draw, regime, method) from tuning-seed validation scores only."""
    sel, log = {}, []
    by = {}
    for s in tune_specs():
        by.setdefault(f"{s['draw']}|{s['regime']}|{s['method']}", []).append(s)
    for key, cands in by.items():
        scored = []
        for s in cands:
            dp = job_dir(root, s) / "done.json"
            if dp.exists():
                rec = json.loads(dp.read_text())
                scored.append((rec["best_validation"], len(scored), s, rec))
            else:
                log.append({"key": key, "candidate": jid(s), "status": "failed_or_missing"})
        if len(scored) != len(cands):
            raise RuntimeError(f"tuning incomplete for {key}: {len(scored)} of {len(cands)}")
        best = min(scored, key=lambda x: (x[0], x[1]))
        sel[key] = {"job": jid(best[2]), "best_validation": best[0], "hp": best[2]["hp"], "hp_override": hp_override(best[2]),
                    "candidates": [{"job": jid(c[2]), "hp_lr": c[2]["hp"]["lr"], "hp_penalty": c[2]["hp"]["penalty"],
                                    "validation": c[0], "fitted_k": c[3]["fitted_k"]} for c in scored]}
    out = {"protocol": PROTOCOL["id"], "protocol_sha256": sha(PROTOCOL), "selected": sel, "failures": log}
    p = phase_root(root) / "selection.json"
    if p.exists():
        raise ValueError("selection already frozen")
    p.write_text(json.dumps(out, indent=2, sort_keys=True))
    return out


def status(root):
    rows = {}
    for arm in ("tune", "final", "default", "ablation"):
        sp = arm_specs(root, arm)
        ids = {jid(s) for s in sp}
        done = sum((job_dir(root, s) / "done.json").exists() for s in {jid(s): s for s in sp}.values())
        fail = sum((job_dir(root, s) / "failed.json").exists() for s in {jid(s): s for s in sp}.values())
        rows[arm] = {"unique_jobs": len(ids), "done": done, "failed": fail}
    draws = sum((phase_root(root) / "draws" / str(d) / "data" / "manifest.json").exists() for d in DRAWS)
    rows["data_draws"] = {"generated": draws, "of": len(DRAWS)}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["init", "data", "train", "select", "status"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--arm", choices=["tune", "final", "default", "ablation"])
    ap.add_argument("--budget", type=float, default=135)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    root = Path(a.root)
    pr = phase_root(root)
    if a.command == "init":
        frozen(pr / "FROZEN_PROTOCOL.json", PROTOCOL)
        print(json.dumps({"protocol_sha256": sha(PROTOCOL)}))
        return
    frozen(pr / "FROZEN_PROTOCOL.json", PROTOCOL)  # refuses to proceed if code and frozen file disagree
    frozen(pr / "FROZEN_PROTOCOL_AMENDMENT_A1.json", AMENDMENT_A1)
    if a.command == "data":
        todo = [(root, d) for d in DRAWS if not (pr / "draws" / str(d) / "data" / "manifest.json").exists()]
        print(json.dumps(run_pool(_data_worker, todo, a.budget, a.workers)))
    elif a.command == "train":
        if a.arm == "final" and load_selection(root) is None:
            raise SystemExit("run select first")
        todo = [(root, s) for s in unique_pending(root, arm_specs(root, a.arm))]
        print(json.dumps({**run_pool(_worker, todo, a.budget, a.workers), "arm": a.arm}))
    elif a.command == "select":
        r = select(root)
        print(json.dumps({"selected": len(r["selected"]), "failures": len(r["failures"])}))
    else:
        print(json.dumps(status(root), indent=2))


if __name__ == "__main__":
    main()
