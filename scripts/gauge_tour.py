"""Five-minute tour of the gauge problem and of M5, printed in the terminal. Run from the repository root:

    PYTHONPATH=. python scripts/gauge_tour.py

Needs numpy, scipy and torch. No GPU, no internet. Parts 4 and 5 read runs/phase22/APP_MODELS.json.
"""
import io
import numpy as np
import torch
from e2lab.physics import graph, simulate, energy, REGIMES
from e2lab.models import GraphDynamics

edges = graph("chain", 6)
rng = np.random.default_rng(0)
y0 = np.concatenate([rng.uniform(-0.55, 0.55, 6), rng.uniform(-0.2, 0.2, 6)])

print("1) The four worlds (true physics, six masses in a chain)")
for r, p in REGIMES.items():
    _, s = simulate(y0, edges, r)
    e = energy(s, edges, p["k"], p["beta"], p["delta_k"])
    print(f"   {r}: {p}  energy start {e[0]:.4f} end {e[-1]:.4f}")

print("\n2) The gauge identity: R3 (k=1.0 plus a 0.3 extra spring) vs R0 with k=1.3")
_, a = simulate(y0, edges, "R3")
_, b = simulate(y0, edges, "R0", override={"k": 1.3})
print("   biggest difference between the two trajectories:", float(np.abs(a - b).max()))
print("   Same motion, different 'stiffness'. Data cannot tell them apart.")

print("\n3) What the trained hybrids report (60 saved checkpoints, true stiffness = 1.0)")
print("   model        fitted k   residual slope   k_eff = k + slope")
for regime in ("R1", "R2"):
    for variant in ("M0", "M2", "M4"):
        for seed in (11, 22, 33):
            path = f"results/{regime}/{variant}/seed_{seed}/model.pt"
            ck = torch.load(path, map_location="cpu", weights_only=True)
            net = GraphDynamics(variant, hidden=ck["hidden"]).eval()
            net.load_state_dict(ck["weights"])
            k = float(net.k.detach())
            slope = 0.0
            if variant != "M0":
                with torch.no_grad():
                    slope = float(net.residual.net(torch.zeros(2))[0])
            print(f"   {regime}-{variant}-s{seed}   {k:7.3f}    {slope:8.3f}         {k + slope:7.3f}")
print("\n   M2 reports k near 0.75 while k + slope is near the tangent stiffness.")
print("   A big residual slope is the label-free warning that k_hat is not physics.")


# ---------------------------------------------------------------------------
# 4) M5, the gauge-fixed model. It is NOT in the 60 original checkpoints.
#    It was added in the Phase 22 gauge study. This reads the same 200 models
#    that the PhyScope app uses (runs/phase22/APP_MODELS.json).
# ---------------------------------------------------------------------------
import json
from math import exp, log
from statistics import mean

from e2lab.matched_budget21_eval import roll
from e2lab.phase22_gauge import load_model

listed = json.load(open("runs/phase22/APP_MODELS.json"))["models"]
print("\n4) M5 (gauge fixed) next to M2 and M4, ten data draws each, start k = 0.7, 180 iterations")
print("   regime  model  k rate   fitted k   residual slope   k + slope   true   RMSE step 50   vs M2")
for regime, true in (("R0", 1.0), ("R1", 1.0), ("R2", 1.0), ("R3", 1.3)):
    for setting, label in (("base", "x1 "), ("tuned", "x10")):
        cell = {v: [m for m in listed if (m["regime"], m["setting"], m["variant"]) == (regime, setting, v)] for v in ("M2", "M4", "M5")}
        rmse = {v: exp(mean(log(m["test_position_rmse_50"]) for m in ms)) for v, ms in cell.items() if ms}
        for v in rmse:
            k, slope = mean(m["fitted_k"] for m in cell[v]), mean(m["residual_slope"] for m in cell[v])
            print(f"   {regime}      {v}     {label}    {k:7.3f}    {round(slope, 3) + 0.0:8.3f}        {k + slope:7.3f}     {true:.2f}    {rmse[v]:.2e}    {rmse[v] / rmse['M2']:5.1f}x")
print("\n   At the base rate (x1) M5 puts all the stiffness into k, but it forecasts worse than M2.")
print("   In R3 it is still short of 1.30, so removing the hiding place is not enough at this budget.")
print("   At the x10 rate the mean k of M5 is within 0.01 of the true value in all four regimes. That")
print("   rate was chosen after seeing the base results, so call it exploratory. One seed per draw:")
print("   five fresh seeds gave 1.06x in R1 (a tie, not a gain) and 0.66x in R2.")
print("   M4 uses penalty 0.01 here and 0.1 in the 60 original checkpoints above, so its k differs.")

# ---------------------------------------------------------------------------
# 5) Run M5 live: load the saved weights, simulate, and compare with the truth.
# ---------------------------------------------------------------------------
print("\n5) M5 live on one saved test trajectory (data draw 301000, 50 steps)")
print("   model               k in the model   position RMSE over the run")
for regime in ("R1", "R3"):
    with np.load(f"runs/phase21/draws/301000/data/{regime}_test.npz") as z:
        true_motion, e, dt = z["states"][:1], z["edges"], float(z["dt"])
    for v in ("M2", "M5"):
        for tag in ("", "-k10"):
            m = next(x for x in listed if x["id"] == f"{regime}-{v}-d301000{tag}")
            net = load_model(m["path"])          # picks the gauge-fixed class for M5
            motion = roll(net, true_motion[:, 0], e, dt, 50)
            err = float(np.sqrt(np.mean((motion[0, :, 0] - true_motion[0, :51, 0]) ** 2)))
            print(f"   {m['id']:<19} {float(net.k.detach()):8.3f}         {err:.2e}")
print("   The app gives the same numbers: Lab, Model study = Gauge study, trajectory 0, 50 steps.")
