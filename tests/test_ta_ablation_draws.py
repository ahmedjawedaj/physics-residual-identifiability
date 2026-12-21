"""Checks for the factor ablation (TA_ABLATE_V1) and the data-draw replication (TA_DRAWS_V1):
frozen protocols, run counts, selection recomputed from raw run files, and analysis hashes."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
AB = BASE / "results" / "ta_ablation_sweep"
DR = BASE / "results" / "ta_draws_sweep"
SPL = ["test", "ood_energy", "ood_size", "ood_topology"]
LAMS = {0.0, 0.001, 0.01, 0.1, 1.0}


def load(path):
    return json.loads(Path(path).read_text())


def test_ablation_protocol_and_counts():
    from e2lab.ta_ablation_sweep import protocol_hash, PROTOCOL
    saved = load(AB / "PROTOCOL.json")
    assert saved["sha256"] == protocol_hash() and saved["protocol"] == PROTOCOL
    runs = [load(p) for p in sorted((AB / "runs").glob("*.json"))]
    assert len(runs) == 360 == len(load(AB / "all_runs.json"))
    assert {r["seed"] for r in runs} == {41, 42, 43, 44, 45}


def test_ablation_selection_recomputed():
    a = load(AB / "ABLATION_ANALYSIS.json")
    runs = [load(p) for p in sorted((AB / "runs").glob("*.json"))]
    m0 = {}
    for r in runs:
        if r["variant"] == "M0":
            m0[(r["condition"], r["regime"], r["seed"])] = r
    checked = 0
    for cond, regs in a["conditions"].items():
        if cond in ("default", "full"):
            continue
        for reg in ("R1", "R2"):
            wrong = 0
            for s in range(41, 46):
                c = [r for r in runs if r["condition"] == cond and r["regime"] == reg and r["seed"] == s and r["variant"] == "M4"]
                assert {r["lambda"] for r in c} == LAMS
                best = min(c, key=lambda r: r["validation_mse"])
                wrong += abs(best["fitted_k"] - 1.0) > 0.10
                checked += 1
            assert wrong == regs[reg]["validation_selected_stiffness_wrong_runs"], (cond, reg)
    assert checked == 6 * 2 * 5


def test_ablation_analysis_hash():
    text = (AB / "ABLATION_ANALYSIS.json").read_text()
    assert (AB / "ABLATION_ANALYSIS.sha256").read_text().split()[0] == hashlib.sha256(text.encode()).hexdigest()


def test_draws_protocol_and_counts():
    from e2lab.ta_draws_sweep import protocol_hash, PROTOCOL
    saved = load(DR / "PROTOCOL.json")
    assert saved["sha256"] == protocol_hash() and saved["protocol"] == PROTOCOL
    runs = [load(p) for p in sorted((DR / "runs").glob("*.json"))]
    # default: 5 draws x 2 regimes x 3 seeds x 6 models, full: 5 draws x 2 regimes x 1 seed x 6 models
    assert len(runs) == 5 * 2 * 3 * 6 + 5 * 2 * 1 * 6 == 240
    assert not {r["draw"] for r in runs} & {651}, "draws must differ from the original dataset seed"


def test_draws_selection_recomputed():
    a = load(DR / "DRAWS_ANALYSIS.json")
    runs = [load(p) for p in sorted((DR / "runs").glob("*.json"))]
    for cond in ("default", "full"):
        for reg in ("R1", "R2"):
            wrong = beat = n = 0
            for d in range(701, 706):
                for s in sorted({r["seed"] for r in runs if r["condition"] == cond}):
                    rr = [r for r in runs if (r["draw"], r["condition"], r["regime"], r["seed"]) == (d, cond, reg, s)]
                    m0 = [r for r in rr if r["variant"] == "M0"][0]
                    c = [r for r in rr if r["variant"] == "M4"]
                    assert {r["lambda"] for r in c} == LAMS
                    b = min(c, key=lambda r: r["validation_mse"])
                    wrong += abs(b["fitted_k"] - 1.0) > 0.10
                    beat += all(b["splits"][sp]["q_rmse_50"] < m0["splits"][sp]["q_rmse_50"] for sp in SPL)
                    n += 1
            x = a["conditions"][cond][reg]
            assert (wrong, n, beat) == (x["wrong"], x["selected_models"], x["beats_m0_all_splits"]), (cond, reg)


def test_draws_headline_numbers():
    a = load(DR / "DRAWS_ANALYSIS.json")["conditions"]
    assert a["default"]["R1"]["wrong"] == 15 and a["default"]["R2"]["wrong"] == 14
    assert a["full"]["R1"]["wrong"] == 5 and a["full"]["R2"]["wrong"] == 0


def test_draws_analysis_hash():
    text = (DR / "DRAWS_ANALYSIS.json").read_text()
    assert (DR / "DRAWS_ANALYSIS.sha256").read_text().split()[0] == hashlib.sha256(text.encode()).hexdigest()


def test_report_quotes_ablation_and_draws_numbers():
    report_path = BASE / "final_report" / "FINAL_RESEARCH_REPORT.md"
    if not report_path.exists():
        import pytest
        pytest.skip("the written report is not part of this repository")
    rep = report_path.read_text()
    a = load(AB / "ABLATION_ANALYSIS.json")["conditions"]
    w = {c: a[c]["R2"]["validation_selected_stiffness_wrong_runs"] for c in ("width", "updates", "data", "full")}
    assert w == {"width": 2, "updates": 5, "data": 3, "full": 1}
    assert "wrong in 2 of 5 seeds with width, 5 with updates and 3 with data, against 1 with all three" in rep
    assert all(a[c]["R1"]["validation_selected_stiffness_wrong_runs"] == 5 for c in a)
    assert "R1 stayed wrong in all 5 seeds in every setup" in rep
    assert "wrong in 15 of 15 R1 runs and 14 of 15 R2 runs" in rep
    assert "R2 recovered in 5 of 5 draws and R1 stayed wrong in 5 of 5" in rep
