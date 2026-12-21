"""Checks for the validation-selection study: frozen protocol, selection rule recomputed from raw run files,
analysis JSON hash, and the numbers quoted in the final report."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SW = BASE / "results" / "ta_validation_sweep"
AN = BASE / "runs" / "phase22" / "analysis"
TANGENT = {"R0": 1.0, "R1": 1.0, "R2": 1.0, "R3": 1.3}


def runs():
    return [json.loads(p.read_text()) for p in sorted((SW / "runs").glob("*.json"))]


def analysis():
    return json.loads((AN / "TA_FEEDBACK_ANALYSIS.json").read_text())["part_c_fresh_seed_validation_sweep"]


def test_protocol_frozen_and_complete():
    from e2lab.ta_validation_sweep import protocol_hash, PROTOCOL
    saved = json.loads((SW / "PROTOCOL.json").read_text())
    assert saved["sha256"] == protocol_hash()
    assert saved["protocol"] == PROTOCOL
    r = runs()
    # 4 regimes x 5 seeds x (1 M0 + 5 penalties)
    assert len(r) == 4 * 5 * 6
    assert set(x["seed"] for x in r) == {41, 42, 43, 44, 45}
    assert not set(x["seed"] for x in r) & {11, 22, 33}, "fresh seeds must differ from the original study"


def test_selection_recomputed_from_raw_files():
    r = [x for x in runs() if x["variant"] == "M4"]
    out = analysis()
    for reg in TANGENT:
        counts = {}
        for s in range(41, 46):
            cand = [x for x in r if x["regime"] == reg and x["seed"] == s]
            assert len(cand) == 5
            lam = min(cand, key=lambda x: x["validation_mse"])["lambda"]
            counts[str(lam)] = counts.get(str(lam), 0) + 1
        saved = {k: v for k, v in out[reg]["selected_by_validation_counts"].items() if v}
        assert counts == saved, reg


def test_selected_stiffness_error_matches_raw():
    r = [x for x in runs() if x["variant"] == "M4"]
    out = analysis()
    for reg in TANGENT:
        errs = []
        for s in range(41, 46):
            cand = [x for x in r if x["regime"] == reg and x["seed"] == s]
            best = min(cand, key=lambda x: x["validation_mse"])
            errs.append(abs(best["fitted_k"] - TANGENT[reg]))
        assert abs(sum(errs) / 5 - out[reg]["validation_selected_mean_stiffness_error"]) < 1e-9


def test_analysis_json_hash():
    text = (AN / "TA_FEEDBACK_ANALYSIS.json").read_text()
    digest = (AN / "TA_FEEDBACK_ANALYSIS.sha256").read_text().split()[0]
    assert hashlib.sha256(text.encode()).hexdigest() == digest


def test_report_numbers_match_json():
    report_path = BASE / "final_report" / "FINAL_RESEARCH_REPORT.md"
    if not report_path.exists():
        import pytest
        pytest.skip("the written report is not part of this repository")
    rep = report_path.read_text()
    c = analysis()
    # validation picks plain M2 in all five seeds in R1 and R2
    assert c["R1"]["selected_by_validation_counts"]["0.0"] == 5
    assert c["R2"]["selected_by_validation_counts"]["0.0"] == 5
    assert "validation chose plain M2 in 5 of 5 seeds" in rep
    # wrong runs and how many beat M0 on every split
    assert c["R1"]["all_trained_runs_stiffness_wrong"] == 10 and c["R2"]["all_trained_runs_stiffness_wrong"] == 10
    assert "10 are wrong in R1 and 10 in R2" in rep
    b1 = set(c["R1"]["all_trained_runs_wrong_and_beat_m0_by_split"].values())
    b2 = set(c["R2"]["all_trained_runs_wrong_and_beat_m0_by_split"].values())
    assert b1 == {8} and b2 == {10}
    assert "8 and 10 of them beat M0 on every split" in rep
    # R2 penalty 0.01 recovers stiffness at the forecast error of plain M2
    f2 = c["R2"]["fixed_penalty"]
    assert round(f2["0.01"]["mean_stiffness_error"], 3) == 0.026
    assert abs(f2["0.01"]["geomean_q_rmse_50_test"] / f2["0.0"]["geomean_q_rmse_50_test"] - 1) < 0.05
    assert "(error 0.026)" in rep
    # R1 penalty 0.01 costs about 25 times
    f1 = c["R1"]["fixed_penalty"]
    assert round(f1["0.01"]["mean_stiffness_error"], 3) == 0.049
    assert round(f1["0.01"]["geomean_q_rmse_50_test"] / f1["0.0"]["geomean_q_rmse_50_test"]) == 25
    assert "(error 0.049) at about 25 times" in rep
    # R0 and R3 pick a large penalty and recover stiffness
    big = sum(c[r]["selected_by_validation_counts"]["1.0"] for r in ("R0", "R3"))
    assert big == 9 and c["R0"]["selected_by_validation_counts"]["0.1"] == 1
    assert max(c[r]["validation_selected_mean_stiffness_error"] for r in ("R0", "R3")) < 0.001
    # test-selection contrast: no change in R1, 2 of 5 differ in R2
    assert c["R1"]["selected_by_test_counts_for_contrast"]["0.0"] == 5
    assert c["R2"]["selected_by_test_counts_for_contrast"]["0.0"] == 3
    # correlation across the 25 runs per regime is negative in R1 and R2
    assert round(c["R1"]["spearman_test_all_trained_runs"], 2) == -0.37
    assert round(c["R2"]["spearman_test_all_trained_runs"], 2) == -0.23
    assert "(-0.37 in R1, -0.23 in R2)" in rep


# ---------------- scaled-up check (TA_SCALED_V1, R1 and R2)
SC = BASE / "results" / "ta_scaled_sweep"


def sc_runs():
    return [json.loads(p.read_text()) for p in sorted((SC / "runs").glob("*.json"))]


def sc_analysis():
    return json.loads((AN / "TA_FEEDBACK_ANALYSIS.json").read_text())["part_d_scaled_check_r1_r2"]


def test_scaled_protocol_frozen_and_complete():
    from e2lab.ta_scaled_sweep import protocol_hash, PROTOCOL
    saved = json.loads((SC / "PROTOCOL.json").read_text())
    assert saved["sha256"] == protocol_hash() and saved["protocol"] == PROTOCOL
    assert (PROTOCOL["hidden"], PROTOCOL["iterations"], PROTOCOL["n_train"]) == (64, 720, 1000)
    r = sc_runs()
    assert len(r) == 2 * 5 * 6 and {x["regime"] for x in r} == {"R1", "R2"}


def test_scaled_training_set_extends_the_original():
    import numpy as np
    for reg in ("R1", "R2"):
        with np.load(BASE / "data" / f"{reg}_train.npz") as a, np.load(SC / "root" / "data" / f"{reg}_train.npz") as b:
            assert b["states"].shape[0] == 1000 and np.array_equal(b["states"][:200], a["states"])
        for split in ("val", "test", "ood_energy", "ood_size", "ood_topology"):
            with np.load(BASE / "data" / f"{reg}_{split}.npz") as a, np.load(SC / "root" / "data" / f"{reg}_{split}.npz") as b:
                assert np.array_equal(a["states"], b["states"])


def test_scaled_selection_recomputed_and_matches_report():
    r = [x for x in sc_runs() if x["variant"] == "M4"]
    out = sc_analysis()
    for reg in ("R1", "R2"):
        counts, errs = {}, []
        for s in range(41, 46):
            best = min([x for x in r if x["regime"] == reg and x["seed"] == s], key=lambda x: x["validation_mse"])
            counts[str(best["lambda"])] = counts.get(str(best["lambda"]), 0) + 1
            errs.append(abs(best["fitted_k"] - 1.0))
        assert counts == {k: v for k, v in out[reg]["selected_by_validation_counts"].items() if v}
        assert out[reg]["validation_selected_stiffness_wrong_runs"] == sum(e > 0.1 for e in errs)
    report_path = BASE / "final_report" / "FINAL_RESEARCH_REPORT.md"
    if not report_path.exists():
        import pytest
        pytest.skip("the written report is not part of this repository")
    rep = report_path.read_text()
    assert out["R1"]["selected_by_validation_counts"]["0.0"] == 5 and round(out["R1"]["validation_selected_mean_stiffness_error"], 2) == 0.26
    assert out["R2"]["selected_by_validation_counts"]["0.001"] == 4 and out["R2"]["selected_by_validation_counts"]["0.0"] == 1
    assert out["R2"]["validation_selected_stiffness_wrong_runs"] == 1
    assert "In R1 validation again chose plain M2 in 5 of 5 seeds (stiffness error 0.26" in rep
    assert "a penalty of 0.001 in 4 of 5 seeds (error 0.03 to 0.05) and plain M2 in one (error 0.24)" in rep
    chosen = [min([x for x in r if x["regime"] == "R2" and x["seed"] == s], key=lambda x: x["validation_mse"]) for s in range(41, 46)]
    good = sorted(abs(x["fitted_k"] - 1.0) for x in chosen if x["lambda"] == 0.001)
    assert 0.03 <= good[0] and good[-1] <= 0.05
    assert all(v == 5 for v in out["R1"]["validation_selected_beats_m0_seeds_of_5"].values())
