"""Compact per-checkpoint table for the gauge lab view. Reads evaluated Phase 22 jobs only, writes GAUGE_LAB.json and its hash.

Cases: seed 11, 10 draws, regimes R1 and R2, k_init 0.3 0.7 1.0 1.5.
  base  = 180 iterations, base k learning rate, methods M2 M4 M5
  tuned = 180 iterations, k learning rate x10, methods M2 M5 (exploratory arm K)
Every number is copied from eval.json. The hidden stiffness index is residual linear slope divided by k_eff.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(root))
from e2lab import phase22_gauge as g  # noqa: E402
from e2lab import matched_budget21_eval as mbev  # noqa: E402

_TEST = {}


def data_weighted(spec_):
    """Residual stiffness seen by the test data: sum(residual*d)/sum(d*d) over all edges and states.
    This is the least squares linear stiffness of the residual force on the displacement actually visited."""
    key = (spec_["draw"], spec_["regime"])
    if key not in _TEST:
        x, e, dt = mbev.read_set(g.draw_root(root, spec_["draw"]), spec_["regime"], "test")
        _TEST[key] = (torch.from_numpy(x), torch.from_numpy(e))
    x, e = _TEST[key]
    model = g.load_model(g.job_dir(root, spec_) / "model.pt")
    with torch.no_grad():
        b, t, c, n = x.shape
        d, prior, resid = model.forces(x.reshape(b * t, c, n), e)
        proj = float((resid * d).sum() / (d * d).sum())
        sec = float(model.residual(torch.tensor([0.4]), torch.tensor([0.0])) / 0.4) if hasattr(model, "residual") else 0.0
        dstd = float(d.std())
    return proj, sec, dstd

SCALES = ["0.0", "0.5", "1.0", "1.5"]
cases = []


def add(setting, spec):
    d = g.job_dir(root, spec)
    ev = json.loads((d / "eval.json").read_text())
    proj, sec, dstd = data_weighted(spec)
    eff = ev["effective"]
    ko = {s: ev["knockout"][s]["pos_rmse"]["50"] for s in SCALES}
    cases.append({"setting": setting, "draw": spec["draw"], "regime": spec["regime"], "method": spec["method"], "k_init": spec["k_init"],
                  "job": g.jid(spec), "fitted_k": ev["fitted_k"], "k_eff": eff["k_eff"], "residual_slope": eff["residual_linear_slope"],
                  "hidden_stiffness_index": eff["residual_linear_slope"] / eff["k_eff"] if eff["k_eff"] else None,
                  "data_weighted_hidden_stiffness_index": proj / (ev["fitted_k"] + proj) if ev["fitted_k"] is not None and (ev["fitted_k"] + proj) else None,
                  "residual_force_share": ev["residual_share"]["share"], "projected_residual_slope": proj, "secant_residual_stiffness_d0.4": sec,
                  "edge_displacement_sd": dstd, "rmse50": ev["sets"]["test"]["pos_rmse"]["50"], "knockout_rmse50": ko})


for d in g.DRAWS:
    for r in g.MAIN_REGIMES:
        for ki in g.K_INITS:
            for m in ("M2", "M4", "M5"):
                add("base", g.spec(d, r, m, g.SEED_BCD, k_init=ki))
            for m in ("M2", "M5"):
                add("tuned", g.spec(d, r, m, g.SEED_BCD, k_init=ki, iterations=g.EXT_K[0], k_lr_mult=g.EXT_K[1]))
out = {"id": "PHASE22_GAUGE_LAB_V1", "scope": "synthetic scalar spring graph, draws 301000 to 301009, optimiser seed 11",
       "knockout_scales": [float(s) for s in SCALES], "knockout_metric": "position RMSE at step 50, test split, residual scaled by the given factor",
       "settings": {"base": "180 iterations, base k learning rate (confirmatory families FB and FE use these jobs)",
                    "tuned": "180 iterations, k learning rate x10 (exploratory arm K, Amendment A2)"},
       "hidden_stiffness_index": "residual linear slope at d=0 divided by k_eff, uses model quantities only. Blind to stiffness the residual carries away from the origin, so it reads about 0 for M5 by construction.",
       "data_weighted_hidden_stiffness_index": "projected residual stiffness over the test displacements divided by (fitted k + projected stiffness). Model and unlabelled inputs only, no truth.", "cases": cases}
od = root / "runs" / "phase22" / "analysis"
(od / "GAUGE_LAB.json").write_text(json.dumps(out))
(od / "GAUGE_LAB.sha256").write_text(hashlib.sha256((od / "GAUGE_LAB.json").read_bytes()).hexdigest() + "\n")
print(len(cases), "cases")
