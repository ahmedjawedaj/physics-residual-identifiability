"""Read-only study API must expose frozen evidence without altering claims."""
from fastapi.testclient import TestClient

from app.backend.main import app
from app.backend.research import ROOT, sha


def test_research_studies_match_frozen_analyses():
    client = TestClient(app)
    response = client.get("/api/research/studies")
    assert response.status_code == 200
    studies = response.json()["studies"]
    assert {x["id"] for x in studies} == {"phase14", "phase15", "phase16", "phase17", "phase18"}
    for entry in studies:
        detail = client.get(f'/api/research/studies/{entry["id"]}')
        assert detail.status_code == 200
        payload = detail.json()
        assert payload["source_label"].startswith("local synthetic")
        assert payload["limitations"]
        assert len(payload["conditions"]) >= 3
        assert payload["primary"] == {"condition": "test", "metric": "position RMSE at declared forecast horizon",
                                      **payload["conditions"]["test"]}
        assert len(payload["provenance"]["analysis_sha256"]) == 64
    challenge = client.get("/api/research/studies/phase17").json()
    ordinary = challenge["primary"]
    assert ordinary["means"]["identified_correct_form"] < ordinary["means"]["M2"]
    assert ordinary["wins"]["count"] == ordinary["wins"]["total"] == 10
    assert challenge["provenance"]["evidence_manifest_sha256"] == sha(
        ROOT / "external_bench" / "physics_challenge17" / "EVIDENCE_MANIFEST.json")
    phase18 = client.get("/api/research/studies/phase18").json()
    assert phase18["primary"]["means"]["shared_correct_form"] < phase18["primary"]["means"]["M2"]
    assert phase18["primary"]["wins"]["count"] == 8
    assert phase18["primary"]["p_value"] == 0.01953125


def test_research_selector_is_allowlisted():
    client = TestClient(app)
    assert client.get("/api/research/studies/../../etc/passwd").status_code in (404, 405)
    assert client.get("/api/research/studies/unknown").status_code == 404


# ---------- Phase 21, official results and D1 endpoints ----------
def test_phase21_endpoint_reports_the_hash_checked_analysis():
    from fastapi.testclient import TestClient
    from app.backend import main
    r = TestClient(main.app).get("/api/research/phase21")
    assert r.status_code == 200
    body = r.json()
    assert len(body["primary"]) == 14 and body["failed_jobs"] == 0
    assert body["primary_rejections"] == sum(x["reject_at_0.05"] for x in body["primary"])
    assert all(len(x["per_draw_difference"]) == 10 for x in body["primary"])
    assert body["provenance"]["status"] == "matches_hash_written_at_analysis_time"


def test_phase21_endpoint_rejects_an_edited_analysis(tmp_path, monkeypatch):
    import shutil
    from fastapi.testclient import TestClient
    from app.backend import main, research
    src = research.ROOT / "runs" / "phase21"
    (tmp_path / "runs" / "phase21" / "analysis").mkdir(parents=True)
    shutil.copy(src / "FROZEN_PROTOCOL.json", tmp_path / "runs" / "phase21" / "FROZEN_PROTOCOL.json")
    for name in ("ANALYSIS.json", "ANALYSIS.sha256"):
        shutil.copy(src / "analysis" / name, tmp_path / "runs" / "phase21" / "analysis" / name)
    monkeypatch.setattr(research, "ROOT", tmp_path)
    client = TestClient(main.app)
    assert client.get("/api/research/phase21").status_code == 200
    target = tmp_path / "runs" / "phase21" / "analysis" / "ANALYSIS.json"
    target.write_text(target.read_text().replace('"p_holm"', '"p_holm_edited"', 1))
    assert client.get("/api/research/phase21").status_code == 409


def test_official_and_d1_endpoints_carry_their_caveats():
    from fastapi.testclient import TestClient
    from app.backend import main
    client = TestClient(main.app)
    o = client.get("/api/research/official").json()
    assert "no published" in o["nri"]["caveat"] or "not the official file" in o["nri"]["caveat"]
    assert o["stuttgart"]["rank_id"][0] == "hybrid" and "agent" in o["stuttgart"]["review_status"]
    d = client.get("/api/research/d1").json()
    assert d["checks"]["pass"] and d["checks"]["total_trajectories"] == 20000


def test_phase21_sums_file_matches_every_listed_file_and_does_not_list_itself():
    import hashlib
    import json
    from pathlib import Path
    base = Path(__file__).resolve().parents[1] / "runs" / "phase21" / "analysis"
    sums = json.loads((base / "SHA256SUMS.json").read_text())
    assert "SHA256SUMS.json" not in sums and len(sums) >= 9
    for name, digest in sums.items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == digest, name


def test_ta_validation_endpoint_matches_the_hashed_analysis_and_protocol():
    import json
    client = TestClient(app)
    r = client.get("/api/research/ta-validation")
    assert r.status_code == 200
    body = r.json()
    raw = json.loads((ROOT / "runs" / "phase22" / "analysis" / "TA_FEEDBACK_ANALYSIS.json").read_text())["part_c_fresh_seed_validation_sweep"]
    assert body["id"] == "TA_VALSWEEP_V1" and body["seeds"] == [41, 42, 43, 44, 45]
    assert body["provenance"]["protocol_sha256"] == raw["protocol_sha256"]
    assert body["provenance"]["analysis_sha256"] == sha(ROOT / "runs" / "phase22" / "analysis" / "TA_FEEDBACK_ANALYSIS.json")
    for reg in ("R0", "R1", "R2", "R3"):
        assert body["regimes"][reg]["selected_by_validation_counts"] == raw[reg]["selected_by_validation_counts"]
        assert sum(body["regimes"][reg]["selected_by_validation_counts"].values()) == 5
    assert body["regimes"]["R1"]["selected_by_validation_counts"]["0.0"] == 5
    assert body["regimes"]["R1"]["validation_selected_mean_stiffness_error"] > body["wrong_threshold"]
    assert any("not a pre-registration" in x for x in body["limitations"])
    d = json.loads((ROOT / "runs" / "phase22" / "analysis" / "TA_FEEDBACK_ANALYSIS.json").read_text())["part_d_scaled_check_r1_r2"]
    sc = body["scaled"]
    assert sc["id"] == "TA_SCALED_V1" and sc["protocol_sha256"] == d["protocol_sha256"]
    assert (sc["setup"]["hidden"], sc["setup"]["iterations"], sc["setup"]["n_train"]) == (64, 720, 1000)
    for reg in ("R1", "R2"):
        assert sc["regimes"][reg]["selected_by_validation_counts"] == d[reg]["selected_by_validation_counts"]
    assert sc["regimes"]["R1"]["selected_by_validation_counts"]["0.0"] == 5
    assert sc["regimes"]["R2"]["selected_by_validation_counts"]["0.001"] == 4
    assert any("scale check" in x.lower() for x in body["limitations"])


def test_ta_validation_endpoint_refuses_a_changed_analysis_file(monkeypatch, tmp_path):
    import shutil
    import app.backend.research as research
    fake = tmp_path / "runs" / "phase22"
    (fake / "analysis").mkdir(parents=True)
    for n in ("TA_FEEDBACK_ANALYSIS.json", "TA_FEEDBACK_ANALYSIS.sha256"):
        shutil.copy(ROOT / "runs" / "phase22" / "analysis" / n, fake / "analysis" / n)
    (fake / "analysis" / "TA_FEEDBACK_ANALYSIS.json").write_text((fake / "analysis" / "TA_FEEDBACK_ANALYSIS.json").read_text() + " ")
    monkeypatch.setattr(research, "P22", fake)
    assert TestClient(app).get("/api/research/ta-validation").status_code == 409
