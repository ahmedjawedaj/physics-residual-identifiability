"""Checks for the label-free diagnostic study (TA_LABELFREE_V1): frozen protocol, run counts, reproducibility,
analysis recomputed from raw run files, analysis hash, and the numbers quoted in the final report."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
LF = BASE / "results" / "ta_label_free"
TAN = {"R0": 1.0, "R1": 1.0, "R2": 1.0, "R3": 1.3}


def load(p):
    return json.loads(Path(p).read_text())


def runs():
    return [load(p) for p in sorted((LF / "runs").glob("*.json"))]


def test_protocol_frozen_and_complete():
    from e2lab.ta_label_free import protocol_hash, PROTOCOL
    saved = load(LF / "PROTOCOL.json")
    assert saved["sha256"] == protocol_hash() and saved["protocol"] == PROTOCOL
    r = runs()
    assert len(r) == 100 == len(load(LF / "all_runs.json"))
    assert {(x["regime"], x["lambda"], x["seed"]) for x in r} == {(g, l, s) for g in TAN for l in PROTOCOL["lambdas"] for s in PROTOCOL["seeds"]}


def test_retrained_models_match_stored_sweep():
    for x in runs():
        assert abs(x["fitted_k"] - x["stored_fitted_k"]) < 1e-5
        assert abs(x["validation_mse"] - x["stored_validation_mse"]) < 1e-9


def test_identity_behind_the_diagnostic():
    # k_eff = k + slope exactly, so |slope| equals the stiffness error when k_eff equals the tangent stiffness
    for x in runs():
        assert abs(x["k_eff"] - (x["fitted_k"] + x["residual_slope"])) < 1e-4, x


def test_analysis_recomputed_from_raw_files():
    a = load(LF / "LABEL_FREE_ANALYSIS.json")
    r = runs()
    flag_wrong = flag_ok = miss = 0
    for x in r:
        wrong = abs(x["fitted_k"] - TAN[x["regime"]]) > 0.10
        flag = abs(x["residual_slope"]) > 0.10
        flag_wrong += flag and wrong
        flag_ok += flag and not wrong
        miss += (not flag) and wrong
    c = a["confusion_all_100"]
    assert (c["flag_and_wrong"], c["flag_not_wrong"], c["no_flag_wrong"]) == (flag_wrong, flag_ok, miss) == (39, 0, 5)
    sel_wrong = sel_flag = 0
    for g in TAN:
        for s in range(41, 46):
            b = min([x for x in r if x["regime"] == g and x["seed"] == s], key=lambda x: x["validation_mse"])
            sel_wrong += abs(b["fitted_k"] - TAN[g]) > 0.10
            sel_flag += abs(b["residual_slope"]) > 0.10
    assert sel_wrong == sel_flag == 10
    assert a["confusion_validation_selected_20"]["flag_and_wrong"] == 10


def test_analysis_hash():
    text = (LF / "LABEL_FREE_ANALYSIS.json").read_text()
    assert (LF / "LABEL_FREE_ANALYSIS.sha256").read_text().split()[0] == hashlib.sha256(text.encode()).hexdigest()


def test_report_quotes_label_free_numbers():
    report_path = BASE / "final_report" / "FINAL_RESEARCH_REPORT.md"
    if not report_path.exists():
        import pytest
        pytest.skip("the written report is not part of this repository")
    rep = report_path.read_text()
    a = load(LF / "LABEL_FREE_ANALYSIS.json")
    c = a["confusion_all_100"]
    assert c["flag_and_wrong"] + c["no_flag_wrong"] == 44
    assert "flagged 39 of 44 wrong models with no false flags, including all 10 wrong validation-selected ones" in rep
    assert "(AUC 0.998, against 0.49 for validation loss)" in rep
    assert round(a["auc_D_for_wrong"], 3) == 0.998 and round(a["auc_validation_mse_higher_means_wrong"], 2) == 0.49
    assert c["no_flag_wrong"] == 5 and "The 5 misses" in rep
