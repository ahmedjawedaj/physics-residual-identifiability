"""Phase 22 gauge study endpoints: hash-checked, allowlisted, numbers equal the stored analysis."""
import json
import shutil

import pytest
from fastapi.testclient import TestClient

from app.backend import research
from app.backend.main import app

client = TestClient(app)
AN = research.P22 / "analysis"


def test_phase22_payload_matches_stored_analysis():
    r = client.get("/api/research/phase22")
    assert r.status_code == 200
    p = r.json()
    a = json.loads((AN / "ANALYSIS.json").read_text())
    assert [t["p_holm"] for t in p["confirmatory"]["FB_init_dependence"]] == [t["p_holm"] for t in a["FB_init_dependence"]["tests"]]
    assert len(p["confirmatory"]["FB_init_dependence"]) + len(p["confirmatory"]["FC_data_efficiency"]) + len(p["confirmatory"]["FE_gauge_fix"]) + len(p["confirmatory"]["FD_knockout_phase21"]) == 26
    assert p["provenance"]["analysis_sha256"] == research.sha(AN / "ANALYSIS.json")
    assert p["provenance"]["status"] == "matches_hash_written_at_analysis_time"
    assert "EXPLORATORY" in p["exploratory"]["status"]
    assert any("total tangent stiffness" in x for x in p["limitations"])


def test_gauge_line_is_visible_in_the_numbers():
    p = client.get("/api/research/phase22").json()
    base = p["confirmatory"]["fitted_k_by_k_init"]["M2|R1"]
    assert base["0.3"] < 0.5 < 1.2 < base["1.5"]
    tuned = p["exploratory"]["tuned_fitted_k_by_k_init"]["R1|M5"]["mean_fitted_k_by_k_init"]
    assert all(abs(v - 1.0) < 0.02 for v in tuned.values())


def test_lab_means_are_the_mean_of_the_per_draw_rows():
    r = client.get("/api/research/phase22/lab", params={"setting": "tuned", "regime": "R2", "method": "M2", "k_init": 0.3}).json()
    assert r["n_draws"] == 10 and len(r["per_draw"]) == 10
    assert r["means"]["fitted_k"] == pytest.approx(sum(x["fitted_k"] for x in r["per_draw"]) / 10)
    assert r["knockout_scales"] == [0.0, 0.5, 1.0, 1.5]
    assert r["geometric_mean_knockout_rmse50"][0] > r["geometric_mean_knockout_rmse50"][2]


def test_knockout_at_scale_one_equals_the_test_rmse():
    r = client.get("/api/research/phase22/lab", params={"setting": "base", "regime": "R1", "method": "M5", "k_init": 1.0}).json()
    for row in r["per_draw"]:
        assert row["knockout_rmse50"]["1.0"] == pytest.approx(row["rmse50"], rel=1e-5)


@pytest.mark.parametrize("q", [
    {"setting": "x"}, {"regime": "R0"}, {"method": "M0"}, {"setting": "tuned", "method": "M4"}, {"k_init": 0.55}, {"regime": "../../etc"},
])
def test_selectors_are_allowlisted(q):
    params = {"setting": "base", "regime": "R1", "method": "M2", "k_init": 0.7, **q}
    assert client.get("/api/research/phase22/lab", params=params).status_code in (404, 422)


def test_a_modified_analysis_file_is_refused(tmp_path, monkeypatch):
    root = tmp_path / "phase22"
    (root / "analysis").mkdir(parents=True)
    for name in ("ANALYSIS.json", "ANALYSIS.sha256", "ANALYSIS_EXT.json", "ANALYSIS_EXT.sha256", "GAUGE_LAB.json", "GAUGE_LAB.sha256"):
        shutil.copy(AN / name, root / "analysis" / name)
    for name in ("FROZEN_PROTOCOL.json", "FROZEN_PROTOCOL_AMENDMENT_A1.json", "FROZEN_PROTOCOL_AMENDMENT_A2.json", "FROZEN_PROTOCOL_AMENDMENT_A3.json"):
        shutil.copy(research.P22 / name, root / name)
    monkeypatch.setattr(research, "P22", root)
    assert client.get("/api/research/phase22").status_code == 200
    data = json.loads((root / "analysis" / "ANALYSIS.json").read_text())
    data["FB_init_dependence"]["tests"][0]["p_holm"] = 0.5
    (root / "analysis" / "ANALYSIS.json").write_text(json.dumps(data))
    assert client.get("/api/research/phase22").status_code == 409


def test_gauge_lab_rows_agree_with_raw_eval_files():
    """Spot check against the raw job output so the compact table cannot drift from it."""
    from e2lab import phase22_gauge as g
    lab = json.loads((AN / "GAUGE_LAB.json").read_text())
    for case in lab["cases"][::37]:
        spec = g.spec(case["draw"], case["regime"], case["method"], g.SEED_BCD, k_init=case["k_init"],
                      **({"iterations": g.EXT_K[0], "k_lr_mult": g.EXT_K[1]} if case["setting"] == "tuned" else {}))
        assert g.jid(spec) == case["job"]
        ev = json.loads((g.job_dir(".", spec) / "eval.json").read_text())
        assert ev["sets"]["test"]["pos_rmse"]["50"] == case["rmse50"]
        assert ev["effective"]["k_eff"] == case["k_eff"]


def test_lab_means_cover_every_cell_and_k_eff_stays_near_truth_for_hybrids():
    cells = client.get("/api/research/phase22").json()["lab_means"]
    assert len(cells) == (3 + 2) * 2 * 4
    for c in cells:
        assert c["n_draws"] == 10
        if c["method"] in ("M2", "M4") and c["setting"] == "base":
            assert abs(c["k_eff"] - 1.0) < 0.06, c


def test_exploratory_arms_are_labelled_and_the_origin_blind_spot_is_in_the_numbers():
    p = client.get("/api/research/phase22").json()
    cells = {(c["setting"], c["regime"], c["method"], c["k_init"]): c for c in p["lab_means"]}
    m5 = cells[("base", "R2", "M5", 0.3)]
    assert abs(m5["hidden_stiffness_index"]) < 0.02          # origin index is blind for M5 ...
    assert m5["data_weighted_hidden_stiffness_index"] > 0.3  # ... the data-weighted index is not
    z = p["exploratory"]["Z_table"]
    assert abs(z["R3|M5"]["mean_fitted_k_by_k_init"]["1.0"] - 1.3) < 0.02
    assert len(p["exploratory"]["F_fresh_seeds"]) == 18
    assert p["provenance"]["amendment_a3_sha256"] == research.sha(research.P22 / "FROZEN_PROTOCOL_AMENDMENT_A3.json")
    assert any("origin only" in x for x in p["limitations"])
