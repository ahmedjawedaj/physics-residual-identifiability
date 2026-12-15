"""Golden parity tests: the API must reproduce stored metrics, and the fixtures must be internally consistent."""
import json
from pathlib import Path

import numpy as np
import pytest

from app.backend import main

FIX = Path(__file__).parent / "fixtures"
GOLD = json.loads((FIX / "physcope_golden.json").read_text())
TSG = json.loads((FIX / "ts_parity_golden.json").read_text())
KEYS = ["position_rmse", "velocity_rmse", "joint_rmse", "final_position_rmse", "energy_drift_reference", "energy_drift_predicted"]


@pytest.mark.parametrize("case", GOLD["cases"], ids=lambda c: c["request"]["model_id"] + "-" + c["request"]["split"])
def test_api_matches_golden(case):
    rec = main.compute(main.RunRequest(**case["request"]), "0" * 32)
    for k in KEYS:
        assert abs(rec["metrics"][k] - case["metrics"][k]) <= GOLD["tolerance_metrics"], k
    got_k, want_k = rec["metrics"]["fitted_k"], case["fitted_k"]
    if want_k is None:
        assert got_k is None  # models without a spring coefficient must keep reporting none
    else:
        assert abs(got_k - want_k) <= GOLD["tolerance_metrics"]
    assert rec["metadata"]["checkpoint_sha256"] == case["checkpoint_sha256"]
    assert rec["metadata"]["dataset_sha256"] == case["dataset_sha256"]
    pred = np.asarray(rec["trajectory"]["prediction"]["position"])
    assert pred.shape[0] == case["frames"]
    assert np.allclose(pred[-1], case["prediction_position_last"], atol=GOLD["tolerance_frames"])
    assert abs(float(np.abs(pred).sum()) - case["prediction_position_sum_abs"]) < 1e-3


def test_golden_covers_every_regime_and_split_kind():
    regimes = {c["request"]["regime"] for c in GOLD["cases"]}
    splits = {c["request"]["split"] for c in GOLD["cases"]}
    assert regimes == {"R0", "R1", "R2", "R3"}
    assert {"test", "ood_energy", "ood_topology", "ood_size"} <= splits


def test_ts_fixture_energy_sanity():
    # the undamped spring must conserve energy to 1e-6 in the reference solution
    c = TSG["cases"][0]
    p = c["params"]
    e = [0.5 * p["mass"] * v * v + 0.5 * p["stiffness"] * q * q for q, v in zip(c["q"], c["v"])]
    assert max(e) - min(e) < 1e-6
    assert len(TSG["cases"]) == 7
