"""Phase 22: is the fitted known-term coefficient an estimate or a prior in disguise?

Background (from Phase 21, exploratory): the total linear stiffness k_eff of M2 is identified (about 0.9999) while its
fitted known-term k is 0.78 against a true 1.0. The learned edge residual contains a linear term d*a(0,0), so the loss is
invariant under k -> k + c, residual slope -> slope - c. Whatever the data say, k is not fixed by them. This phase tests
that reading directly and tests a hard architectural fix (M5: the residual is forced to have zero slope in d at the
origin, so k_eff = k and k becomes the identified total stiffness).

Questions, each with a pre-registered test family (see PROTOCOL):
  B  Does the fitted k follow the initial k_init (M2, M4, M5)?
  C  How does the physics prior pay off as training data shrink (M0, M1, M2, M4, M5)?
  E  Does the gauge-fixed M5 recover k better than M2 and M4 at equal budget?
  D  How much of each Phase 21 model sits in its residual (knockout), see e2lab.phase22_analysis.
Rules enforced in code: training reads train (first n_train trajectories) and val only, the protocol is hashed before any
job runs and a later difference raises, evaluation refuses to run until every training job is finished.
Synthetic data only. Nothing here is measured, external or independently reproduced.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import matched_budget21 as mb
from .models import GraphDynamics, rollout
from .train import read_split, sample_windows
from .train_fair import multi_horizon_validation

DRAWS = mb.DRAWS
MAIN_REGIMES = ["R1", "R2"]
CTRL_REGIMES = ["R0", "R3"]
BASE = {"lr": 0.012, "hidden": 16, "iterations": 180, "horizon": 5, "batch": 32}
M4_PENALTY = 0.01
K_INITS = [0.3, 0.7, 1.0, 1.5]
N_TRAINS = [10, 20, 40, 80, 200]
DEFAULT_K_INIT = 0.7
FULL_N = 200
SEEDS_E = [11, 22]
SEED_BCD = 11
KNOCK_SCALES = [0.0, 0.5, 1.0, 1.5]
H = (10, 50, 100, 200)

PROTOCOL = {
    "id": "PHASE22_GAUGE_V1",
    "status": "frozen before any Phase 22 job was run",
    "origin_of_hypotheses": "Written after the Phase 21 identification table was seen (exploratory). The protocol is frozen before any Phase 22 training, test or OOD data were read, so these tests are confirmatory for Phase 22 data only.",
    "scope": "synthetic scalar-coordinate spring graph, locally generated Phase 21 draws 301000 to 301009, not external, measured or independently reproduced",
    "data": "runs/phase21/draws/<draw>, train, val, test and OOD files exactly as generated in Phase 21. Training uses the first n_train train trajectories only.",
    "methods": {
        "M0": "known linear spring, fitted k, no residual",
        "M1": "residual network only",
        "M2": "known spring plus residual, k initialised at k_init",
        "M4": "M2 plus projection penalty 0.01",
        "M5": "M2 whose residual is d*(a(d^2,w^2)-a(0,0)) + w*b(d^2,w^2). The linear d-slope of the residual is zero by construction, so k_eff = k.",
    },
    "budget": BASE, "m4_penalty": M4_PENALTY,
    "optimizer": "Adam, gradient clip 2.0, differentiable RK4, validation-selected checkpoint (same loop as e2lab.train_fair)",
    "arms": {
        "B": {"what": "k_init sweep", "methods": ["M2", "M4", "M5"], "regimes": MAIN_REGIMES, "k_init": K_INITS, "n_train": FULL_N, "seed": SEED_BCD, "draws": 10},
        "C": {"what": "training-set size sweep", "methods": ["M0", "M1", "M2", "M4", "M5"], "regimes": MAIN_REGIMES, "n_train": N_TRAINS, "k_init": DEFAULT_K_INIT, "seed": SEED_BCD, "draws": 10},
        "E": {"what": "gauge fix head to head", "methods": ["M2", "M4", "M5"], "regimes": MAIN_REGIMES, "k_init": DEFAULT_K_INIT, "n_train": FULL_N, "seeds": SEEDS_E, "draws": 10,
              "controls": "R0 and R3, seed 11, exploratory"},
    },
    "unit": "data draw (10). Every test is an exact two-sided sign-flip on 10 paired draw differences. Holm correction inside each family.",
    "families": {
        "FB": {"statistic": "per draw, OLS slope of fitted k on k_init over the four k_init values, at seed 11, test of mean slope = 0",
               "tests": ["M2 R1", "M2 R2", "M4 R1", "M4 R2", "M5 R1", "M5 R2"],
               "expectation_written_before_data": "M2 slopes clearly positive. M5 slopes near zero. M4 slope in R2 smaller than M2 slope in R2 (descriptive). A non-rejection is not evidence of zero, a bootstrap interval is reported."},
        "FC": {"statistic": "per draw difference of log position RMSE at step 50 on the test split, first minus second, seed 11",
               "tests": ["M2-M0 n=10 R1", "M2-M0 n=10 R2", "M2-M0 n=200 R1", "M2-M0 n=200 R2",
                         "M1-M2 n=10 R1", "M1-M2 n=10 R2", "M5-M2 n=10 R1", "M5-M2 n=10 R2"]},
        "FE": {"statistic": "per draw, mean over seeds 11 and 22 of the metric difference, first minus second",
               "tests": ["abs k error vs 1.0: M5-M2 R1, M5-M2 R2, M5-M4 R1, M5-M4 R2",
                         "log position RMSE step 50 test: M5-M2 R1, M5-M2 R2, M5-M4 R1, M5-M4 R2"]},
        "FD": {"statistic": "Phase 21 final tuned models, per draw mean over seeds 11, 22, 33 of log knockout ratio log(RMSE50 residual removed / RMSE50 intact), difference first minus second",
               "tests": ["M2-M4 R1", "M2-M4 R2", "M2-P25 R1", "M2-P25 R2"]},
    },
    "exploratory": ["R0 and R3 controls", "OOD splits for arm E", "knockout scale curve and residual share", "k_eff error versus k_init", "all other pairings"],
    "reported_regardless": ["failed or non-finite runs", "negative and null results", "every method and regime"],
    "interpretation_limit": "k_eff = k + residual slope is an identity of the model class. Which part of the linear stiffness 'belongs' to the known term is a convention that data cannot fix. M5 adopts the convention that all linear stiffness belongs to k. In R3 that convention is not the true split by construction.",
    "claim_limits": "Ten synthetic data draws, one mechanism family, one network width (16) unless stated, one iteration budget (180).",
}


AMENDMENT_A1 = {
    "id": "PHASE22_GAUGE_AMENDMENT_A1",
    "written": "after the 800 base jobs of PHASE22_GAUGE_V1 were trained, evaluated and analysed, before any job of arms G, H or N was run",
    "reason": "The base results showed (i) fitted k follows k_init for M2 and M4 (gauge freedom), (ii) the gauge-fixed M5 identifies k but forecasts 3 to 4 times worse at the 180-iteration budget, "
              "(iii) no data-scarcity crossover down to n_train = 10 (M0 stays at its model-error floor, all methods flat in n), so the n axis did not bind. Arms G, H and N follow up those three readings.",
    "status": "ALL ARMS BELOW ARE EXPLORATORY. No confirmatory family. Paired sign-flip p values are reported unadjusted and labelled exploratory. The base families and base results are not changed.",
    "arms": {
        "G": {"question": "Is M5 optimisation-limited? M2 and M5 with iterations 720 and or k learning rate multiplied by 10 (separate Adam group for log_k).",
              "methods": ["M2", "M5"], "regimes": MAIN_REGIMES, "settings": [[720, 1.0], [180, 10.0], [720, 10.0]], "seed": SEED_BCD, "draws": 10},
        "H": {"question": "Where does data scarcity start? n_train 2 and 5.", "methods": ["M0", "M1", "M2", "M5"], "regimes": MAIN_REGIMES, "n_train": [2, 5], "seed": SEED_BCD, "draws": 10},
        "N": {"question": "Noisy measurements. Gaussian noise of sigma 0.003, 0.01, 0.03 added once to every coordinate of the training and validation states (fixed noisy dataset, own seed stream). Test states are clean.",
              "methods": ["M0", "M1", "M2", "M5"], "regimes": MAIN_REGIMES, "sigma": [0.003, 0.01, 0.03], "n_train": [10, 200], "seed": SEED_BCD, "draws": 10},
    },
    "unchanged": ["base protocol and families", "budget", "optimizer", "data draws"],
}
AMENDMENT_A2 = {
    "id": "PHASE22_GAUGE_AMENDMENT_A2",
    "written": "after the 1560 jobs of the base protocol and Amendment A1 were trained, evaluated and analysed, before any job of arms K or S was run",
    "reason": "Arm G showed M5 reaches the forecast accuracy of M2 once the k learning rate is multiplied by 10 at 180 iterations. Two readings must be checked before that is believed: "
              "(i) M2 with the same faster k learning rate must still follow k_init (gauge), otherwise the faster rate itself would be the identifier, "
              "(ii) the M5 versus M2 forecast result must not be one lucky optimiser seed.",
    "status": "ALL ARMS BELOW ARE EXPLORATORY. No confirmatory family. Exact sign-flip p values are reported with Holm inside each arm and labelled exploratory.",
    "arms": {
        "K": {"question": "At the tuned optimiser (180 iterations, k learning rate x10) does fitted k still follow k_init for M2 and not for M5?",
              "methods": ["M2", "M5"], "regimes": MAIN_REGIMES, "k_init": [0.3, 0.7, 1.0, 1.5], "iterations": 180, "k_lr_mult": 10.0, "seed": SEED_BCD, "draws": 10,
              "ood": "evaluated on the OOD splits too"},
        "S": {"question": "Is M5 minus M2 at the tuned optimiser stable over optimiser seeds?",
              "methods": ["M2", "M5"], "regimes": MAIN_REGIMES, "iterations": 180, "k_lr_mult": 10.0, "seeds": [22, 33], "draws": 10,
              "ood": "evaluated on the OOD splits too"},
    },
    "unchanged": ["base protocol and families", "Amendment A1 arms", "budget", "optimizer", "data draws"],
}
AMENDMENT_A3 = {
    "id": "PHASE22_GAUGE_AMENDMENT_A3",
    "written": "after the 1760 jobs of the base protocol and Amendments A1 and A2 were trained, evaluated and analysed, and after an adversarial review of the report, before any job of arms L, P, Z or F was run",
    "reason": "The review raised five objections that need new jobs: (i) the M2 slope fell from 0.88 to 0.34 under a k learning rate multiplier of 10, so a dose response over the multiplier is needed to see whether a large enough multiplier makes M2 look identified, "
              "(ii) the M4 penalty was tested at 0.01 only while Phase 21 selected larger penalties, (iii) the regimes R0 and R3 were run only at the base optimiser and R3 is the one regime where the all-linear-stiffness-in-k convention can be wrong, "
              "(iv) M2 was run at lr 0.012 while Phase 21 selected 0.024 for most cells, and (v) optimiser seeds 22 and 33 are too few and seed 11 motivated A2.",
    "status": "ALL ARMS BELOW ARE EXPLORATORY. No confirmatory family. Exact sign-flip p values are reported with Holm inside each arm. Arm F adds fresh optimiser seeds and is the only arm meant to support a seed-level statement.",
    "arms": {
        "L": {"question": "Dose response of the fitted-k dependence on k_init against the k learning rate multiplier.", "methods": ["M2", "M5"], "regimes": MAIN_REGIMES, "k_init": [0.3, 0.7, 1.0, 1.5], "k_lr_mult": [3.0, 30.0, 100.0], "iterations": 180, "seed": SEED_BCD, "draws": 10,
              "note": "multipliers 1 and 10 already exist as arm B and arm K"},
        "P": {"question": "Does a larger residual penalty identify k for M4?", "methods": ["M4"], "regimes": MAIN_REGIMES, "k_init": [0.3, 0.7, 1.0, 1.5], "penalty": [0.1, 1.0], "iterations": 180, "seed": SEED_BCD, "draws": 10},
        "Z": {"question": "Controls R0 and R3 at the tuned optimiser. In R3 the true total linear stiffness is 1.30.", "methods": ["M2", "M5"], "regimes": CTRL_REGIMES, "k_init": [0.3, 0.7, 1.0, 1.5], "iterations": 180, "k_lr_mult": 10.0, "seed": SEED_BCD, "draws": 10},
        "F": {"question": "M5 versus M2 over fresh optimiser seeds with M2 also given the Phase 21 learning rate 0.024.", "methods": ["M2", "M5"], "regimes": MAIN_REGIMES, "k_init": 0.7, "seeds": [44, 55, 66, 77, 88],
              "settings": [{"lr": 0.012, "k_lr_mult": 10.0}, {"lr": 0.024, "k_lr_mult": 10.0}], "iterations": 180, "draws": 10, "ood": "evaluated on the OOD splits too"},
    },
    "unchanged": ["base protocol and families", "Amendments A1 and A2 arms", "budget", "data draws"],
}
EXT_L_MULTS = [3.0, 30.0, 100.0]
EXT_P_PENALTIES = [0.1, 1.0]
EXT_F_SEEDS = [44, 55, 66, 77, 88]
EXT_F_SETTINGS = [(0.012, 10.0), (0.024, 10.0)]
EXT_K = (180, 10.0)
EXT_S_SEEDS = [22, 33]
EXT_SIGMAS = [0.003, 0.01, 0.03]
EXT_G = [(720, 1.0), (180, 10.0), (720, 10.0)]
EXT_H = [2, 5]
EXT_N = [10, 200]


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def phase_root(root) -> Path:
    return Path(root) / "runs" / "phase22"


def draw_root(root, draw) -> Path:
    return Path(root) / "runs" / "phase21" / "draws" / str(draw)


def spec(draw, regime, method, seed, k_init=DEFAULT_K_INIT, n_train=FULL_N, noise=0.0, k_lr_mult=1.0, iterations=None, lr=None, penalty=None):
    """Optional keys appear only when they differ from the Phase 22 base, so base job ids never change."""
    hp = {**BASE, "penalty": M4_PENALTY if method == "M4" else 0.0}
    if iterations is not None and iterations != BASE["iterations"]:
        hp["iterations"] = int(iterations)
    if k_lr_mult != 1.0:
        hp["k_lr_mult"] = float(k_lr_mult)
    if lr is not None and lr != BASE["lr"]:
        hp["lr"] = float(lr)
    if penalty is not None and penalty != hp["penalty"]:
        hp["penalty"] = float(penalty)
    out = {"draw": int(draw), "regime": regime, "method": method, "seed": int(seed),
           "k_init": float(k_init), "n_train": int(n_train), "hp": hp}
    if noise > 0:
        out["noise"] = float(noise)
    return out


def jid(s) -> str:
    return sha(s)[:14]


def arm_specs(arm):
    out = []
    if arm in ("B", "all"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for m in ("M2", "M4", "M5"):
                    for ki in K_INITS:
                        out.append(spec(d, r, m, SEED_BCD, k_init=ki))
    if arm in ("C", "all"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for m in ("M0", "M1", "M2", "M4", "M5"):
                    for n in N_TRAINS:
                        out.append(spec(d, r, m, SEED_BCD, n_train=n))
    if arm in ("E", "all"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for m in ("M2", "M4", "M5"):
                    for s in SEEDS_E:
                        out.append(spec(d, r, m, s))
            for r in CTRL_REGIMES:
                for m in ("M2", "M4", "M5"):
                    out.append(spec(d, r, m, SEED_BCD))
    if arm in ("G", "ext", "every"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for m in ("M2", "M5"):
                    for it, mult in EXT_G:
                        out.append(spec(d, r, m, SEED_BCD, iterations=it, k_lr_mult=mult))
    if arm in ("H", "ext", "every"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for m in ("M0", "M1", "M2", "M5"):
                    for n in EXT_H:
                        out.append(spec(d, r, m, SEED_BCD, n_train=n))
    if arm in ("N", "ext", "every"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for m in ("M0", "M1", "M2", "M5"):
                    for sg in EXT_SIGMAS:
                        for n in EXT_N:
                            out.append(spec(d, r, m, SEED_BCD, n_train=n, noise=sg))
    if arm in ("K", "ext2", "every2"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for m in ("M2", "M5"):
                    for ki in K_INITS:
                        out.append(spec(d, r, m, SEED_BCD, k_init=ki, iterations=EXT_K[0], k_lr_mult=EXT_K[1]))
    if arm in ("S", "ext2", "every2"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for m in ("M2", "M5"):
                    for sd in EXT_S_SEEDS:
                        out.append(spec(d, r, m, sd, iterations=EXT_K[0], k_lr_mult=EXT_K[1]))
    if arm in ("L", "ext3", "every3"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for m in ("M2", "M5"):
                    for mult in EXT_L_MULTS:
                        for ki in K_INITS:
                            out.append(spec(d, r, m, SEED_BCD, k_init=ki, k_lr_mult=mult))
    if arm in ("P", "ext3", "every3"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for pen in EXT_P_PENALTIES:
                    for ki in K_INITS:
                        out.append(spec(d, r, "M4", SEED_BCD, k_init=ki, penalty=pen))
    if arm in ("Z", "ext3", "every3"):
        for d in DRAWS:
            for r in CTRL_REGIMES:
                for m in ("M2", "M5"):
                    for ki in K_INITS:
                        out.append(spec(d, r, m, SEED_BCD, k_init=ki, iterations=EXT_K[0], k_lr_mult=EXT_K[1]))
    if arm in ("F", "ext3", "every3"):
        for d in DRAWS:
            for r in MAIN_REGIMES:
                for m in ("M2", "M5"):
                    for sd in EXT_F_SEEDS:
                        for lr_, mult in EXT_F_SETTINGS:
                            out.append(spec(d, r, m, sd, iterations=EXT_K[0], k_lr_mult=mult, lr=lr_))
    if arm == "every":
        out = arm_specs("all") + out
    if arm == "every2":
        out = arm_specs("every") + out
    if arm == "every3":
        out = arm_specs("every2") + out
    seen, uniq = set(), []
    for s in out:
        j = jid(s)
        if j not in seen:
            seen.add(j)
            uniq.append(s)
    return uniq


def job_dir(root, s) -> Path:
    return phase_root(root) / "models" / str(s["draw"]) / jid(s)


def is_done(root, s) -> bool:
    d = job_dir(root, s)
    return (d / "done.json").exists() or (d / "failed.json").exists()


# ------------------------------------------------------------------ models
class GaugeFixedResidual(nn.Module):
    """Odd edge force with zero slope in d at the origin: d*(a-a0) + w*b."""

    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, d, w):
        x = torch.stack([d * d, w * w], dim=-1)
        a, b = self.net(x).unbind(dim=-1)
        a0 = self.net(torch.zeros(2, dtype=d.dtype, device=d.device))[0]
        return d * (a - a0) + w * b


class GaugeFixedDynamics(GraphDynamics):
    def __init__(self, k_init=DEFAULT_K_INIT, hidden=16):
        super().__init__("M2", k_init=k_init, hidden=hidden)
        self.residual = GaugeFixedResidual(hidden)


class ScaledResidual(nn.Module):
    def __init__(self, inner, scale):
        super().__init__()
        self.inner = inner
        self.scale = float(scale)

    def forward(self, d, w):
        return self.scale * self.inner(d, w)


def build(method, k_init, hidden):
    if method == "M5":
        return GaugeFixedDynamics(k_init=k_init, hidden=hidden)
    return GraphDynamics(method, k_init=k_init, hidden=hidden)


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = build(ck["variant"], ck["k_init"], ck["hidden"])
    m.load_state_dict(ck["weights"])
    m.eval()
    return m


def effective(model):
    with torch.no_grad():
        e = torch.tensor([0.02])
        z = torch.tensor([0.0])
        k_part = model.k if model.k is not None else torch.tensor(0.0)
        res = (lambda d, w: model.residual(d, w)) if hasattr(model, "residual") else (lambda d, w: torch.zeros_like(d))
        return {"k_eff": float((k_part * e + res(e, z)) / 0.02), "c_eff": float((k_part * z + res(z, e)) / 0.02),
                "residual_linear_slope": float(res(e, z) / 0.02)}


# ------------------------------------------------------------------ training
def fit(root, s, out):
    torch.set_num_threads(1)
    torch.manual_seed(s["seed"])
    rng = np.random.default_rng(s["seed"])
    hp = s["hp"]
    dr = draw_root(root, s["draw"])
    train, edges, dt = read_split(dr, s["regime"], "train")
    train = train[: s["n_train"]]
    val, ve, vd = read_split(dr, s["regime"], "val")
    assert torch.equal(edges, ve) and abs(dt - vd) < 1e-7
    if s.get("noise"):
        ridx = list(mb.REGIMES if hasattr(mb, "REGIMES") else ["R0", "R1", "R2", "R3"]).index(s["regime"])
        gen = np.random.default_rng(np.random.SeedSequence([s["draw"], 22000, ridx, int(round(s["noise"] * 1e4))]))
        full = read_split(dr, s["regime"], "train")[0]
        noise_train = torch.from_numpy(gen.normal(0.0, s["noise"], full.shape).astype(np.float32))
        train = (full + noise_train)[: s["n_train"]]
        val = val + torch.from_numpy(gen.normal(0.0, s["noise"], val.shape).astype(np.float32))
    scales = train.std(dim=(0, 1, 3), unbiased=False).clamp(min=.05).reshape(1, 2, 1)
    model = build(s["method"], s["k_init"], hp["hidden"])
    mult = hp.get("k_lr_mult", 1.0)
    if mult != 1.0 and model.k is not None:
        k_params = [model.log_k]
        other = [p for n_, p in model.named_parameters() if n_ != "log_k" and p.requires_grad]
        opt = torch.optim.Adam([{"params": other, "lr": hp["lr"]}, {"params": k_params, "lr": hp["lr"] * mult}])
    else:
        opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=hp["lr"])
    best, best_state, best_step, trace = np.inf, None, 0, []
    t0 = time.monotonic()
    for step in range(1, hp["iterations"] + 1):
        model.train()
        obs = sample_windows(train, hp["horizon"], hp["batch"], rng)
        pred = rollout(model, obs[:, 0], edges, dt, hp["horizon"])
        mse = (((pred[:, 1:] - obs[:, 1:]) / scales.unsqueeze(1)) ** 2).mean()
        penalty = model.penalty(obs, edges)
        loss = mse / (dt * hp["horizon"]) ** 2 + hp["penalty"] * penalty
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        if step == 1 or step % 20 == 0 or step == hp["iterations"]:
            score, _ = multi_horizon_validation(model, val, edges, dt, scales)
            trace.append({"step": step, "val": score, "train_mse": float(mse.detach())})
            if score < best:
                best, best_state, best_step = score, {k: v.detach().clone() for k, v in model.state_dict().items()}, step
    model.load_state_dict(best_state)
    model.eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": best_state, "variant": s["method"], "hidden": hp["hidden"], "k_init": s["k_init"]}, out / "model.pt")
    info = {"spec": s, "job": jid(s), "best_validation": best, "best_step": best_step,
            "fitted_k": float(model.k.detach()) if model.k is not None else None,
            "seconds": round(time.monotonic() - t0, 2), "trace": trace,
            "integrity": "Only train (first n_train trajectories) and val files were read."}
    info["model_sha256"] = hashlib.sha256((out / "model.pt").read_bytes()).hexdigest()
    (out / "done.json").write_text(json.dumps(info, indent=2))
    return info


def _train_worker(args):
    root, s = args
    d = job_dir(root, s)
    try:
        fit(root, s, d)
        return jid(s), "ok"
    except Exception as e:  # recorded, never hidden
        d.mkdir(parents=True, exist_ok=True)
        (d / "failed.json").write_text(json.dumps({"spec": s, "error": repr(e), "trace": traceback.format_exc()[-1500:]}, indent=2))
        return jid(s), "failed"


# ------------------------------------------------------------------ evaluation
def residual_share(model, states, edges):
    if not hasattr(model, "residual"):
        return None
    with torch.no_grad():
        b, t, c, n = states.shape
        _, prior, resid = model.forces(states.reshape(b * t, c, n), edges)
        tot = prior + resid
        return {"rms_residual": float(resid.square().mean().sqrt()), "rms_total": float(tot.square().mean().sqrt()),
                "share": float(resid.square().mean().sqrt() / tot.square().mean().sqrt().clamp(min=1e-12))}


def eval_job(root, s, level):
    from . import matched_budget21_eval as ev
    d = job_dir(root, s)
    model = load_model(d / "model.pt")
    dr = draw_root(root, s["draw"])
    sets = ["test", "ood_energy", "ood_size", "ood_topology"] if level == "ood" else ["test"]
    rec = {"spec": s, "job": jid(s), "fitted_k": float(model.k.detach()) if model.k is not None else None,
           "effective": effective(model), "sets": {}}
    truth = {}
    for S in sets:
        x, e, dt = ev.read_set(dr, s["regime"], S)
        truth[S] = (x, e, dt)
        pred = ev.roll(model, x[:, 0], e, dt, 200)
        r, _ = ev.summarize(pred, x, H)
        rec["sets"][S] = r
    x, e, dt = truth["test"]
    rec["residual_share"] = residual_share(model, torch.from_numpy(x), torch.from_numpy(e))
    if hasattr(model, "residual"):
        rec["knockout"] = {}
        for sc in KNOCK_SCALES:
            m = copy.deepcopy(model)
            m.residual = ScaledResidual(model.residual, sc)
            pred = ev.roll(m, x[:, 0], e, dt, 200)
            r, _ = ev.summarize(pred, x, H)
            rec["knockout"][str(sc)] = {"pos_rmse": r["pos_rmse"], "vel_rmse": r["vel_rmse"]}
    (d / "eval.json").write_text(json.dumps(rec, indent=2))
    return rec


def _eval_worker(args):
    root, s, level = args
    torch.set_num_threads(1)
    try:
        if (job_dir(root, s) / "eval.json").exists():
            return jid(s), "exists"
        eval_job(root, s, level)
        return jid(s), "ok"
    except Exception as e:
        (job_dir(root, s) / "eval_failed.json").write_text(json.dumps({"error": repr(e), "trace": traceback.format_exc()[-1500:]}, indent=2))
        return jid(s), "failed"


def frozen(path, obj):
    mb.frozen(path, obj)


def check_data(root):
    """Pin the Phase 21 draws: every data file must match the hash written when it was generated."""
    bad, n = [], 0
    for d in DRAWS:
        dr = draw_root(root, d)
        rec = json.loads((dr / "data_files_sha256.json").read_text())
        for name, h in rec.items():
            n += 1
            if hashlib.sha256((dr / "data" / name).read_bytes()).hexdigest() != h:
                bad.append(f"{d}/{name}")
    return {"files": n, "mismatches": bad}


def status(root):
    rows = {}
    for arm in ("B", "C", "E", "all", "G", "H", "N", "every", "ext2", "ext3"):
        sp = arm_specs(arm)
        rows[arm] = {"unique_jobs": len(sp),
                     "done": sum((job_dir(root, s) / "done.json").exists() for s in sp),
                     "failed": sum((job_dir(root, s) / "failed.json").exists() for s in sp),
                     "evaluated": sum((job_dir(root, s) / "eval.json").exists() for s in sp)}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["init", "train", "eval", "status", "check-data"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--arm", choices=["B", "C", "E", "all", "G", "H", "N", "ext", "every", "K", "S", "ext2", "every2", "L", "P", "Z", "F", "ext3", "every3"], default="all")
    ap.add_argument("--budget", type=float, default=150)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    root = Path(a.root)
    pr = phase_root(root)
    if a.command == "check-data":
        print(json.dumps(check_data(root)))
        return
    proto = dict(PROTOCOL)
    proto["phase21_data_pin"] = {str(d): hashlib.sha256((draw_root(root, d) / "data_files_sha256.json").read_bytes()).hexdigest() for d in DRAWS}
    frozen(pr / "FROZEN_PROTOCOL.json", proto)
    if a.arm in ("G", "H", "N", "ext", "every", "K", "S", "ext2", "every2") and a.command in ("train", "eval") or (pr / "FROZEN_PROTOCOL_AMENDMENT_A1.json").exists():
        frozen(pr / "FROZEN_PROTOCOL_AMENDMENT_A1.json", AMENDMENT_A1)
    if a.arm in ("K", "S", "ext2", "every2", "L", "P", "Z", "F", "ext3", "every3") and a.command in ("train", "eval") or (pr / "FROZEN_PROTOCOL_AMENDMENT_A2.json").exists():
        frozen(pr / "FROZEN_PROTOCOL_AMENDMENT_A2.json", AMENDMENT_A2)
    if a.arm in ("L", "P", "Z", "F", "ext3", "every3") and a.command in ("train", "eval") or (pr / "FROZEN_PROTOCOL_AMENDMENT_A3.json").exists():
        frozen(pr / "FROZEN_PROTOCOL_AMENDMENT_A3.json", AMENDMENT_A3)
    if a.command == "init":
        print(json.dumps({"protocol_sha256": sha(proto), "data_check": check_data(root)}))
    elif a.command == "train":
        todo = [(root, s) for s in arm_specs(a.arm) if not is_done(root, s)]
        print(json.dumps({**mb.run_pool(_train_worker, todo, a.budget, a.workers), "arm": a.arm}))
    elif a.command == "eval":
        allsp = arm_specs("every3" if (pr / "FROZEN_PROTOCOL_AMENDMENT_A3.json").exists() else "every2" if (pr / "FROZEN_PROTOCOL_AMENDMENT_A2.json").exists() else "every" if (pr / "FROZEN_PROTOCOL_AMENDMENT_A1.json").exists() else "all")
        pending = [s for s in allsp if not is_done(root, s)]
        if pending:
            raise SystemExit(f"{len(pending)} training jobs unfinished, refusing to evaluate")
        if any((job_dir(root, s) / "failed.json").exists() for s in allsp):
            print("note: some jobs failed and are reported as failures")
        ood = {jid(s) for s in arm_specs("E")} | {jid(s) for s in arm_specs("ext2")} | {jid(s) for s in arm_specs("F")}
        todo = [(root, s, "ood" if jid(s) in ood else "test") for s in allsp if (job_dir(root, s) / "done.json").exists()
                and not (job_dir(root, s) / "eval.json").exists()]
        print(json.dumps(mb.run_pool(_eval_worker, todo, a.budget, a.workers)))
    else:
        print(json.dumps(status(root), indent=2))


if __name__ == "__main__":
    main()
