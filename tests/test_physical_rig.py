"""Tests for the D4 rig validator. Data here are synthetic and labelled so."""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "physical_rig"))
import rig_validate  # noqa: E402


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("rig_demo")
    subprocess.run([sys.executable, str(ROOT / "physical_rig" / "make_demo_rig.py"), str(out)], check=True, capture_output=True)
    return out


def mutated(demo, tmp_path, fn):
    dst = tmp_path / "ds"
    shutil.copytree(demo, dst)
    m = json.loads((dst / "manifest.json").read_text())
    fn(m, dst)
    (dst / "manifest.json").write_text(json.dumps(m))
    return rig_validate.run(dst)


def failed(r):
    return {c["check"] for c in r["checks"] if not c["pass"]}


def test_demo_passes_structure_but_is_never_d4_evidence(demo):
    r = rig_validate.run(demo)
    assert r["structural_pass"] is True
    assert r["origin"] == "synthetic_demo"
    assert r["d4_evidence_complete"] is False


def test_physical_origin_without_attestation_is_not_complete(demo, tmp_path):
    def f(m, d):
        m["origin"] = "physical"
    r = mutated(demo, tmp_path, f)
    assert r["structural_pass"] and not r["human_attestation_present"]
    assert r["d4_evidence_complete"] is False


def test_physical_origin_with_attestation_is_complete(demo, tmp_path):
    def f(m, d):
        m["origin"] = "physical"
        m["attestation"] = {"recorded_by": "test person", "date": "2026-12-12", "statement": "test only"}
    r = mutated(demo, tmp_path, f)
    assert r["d4_evidence_complete"] is True


def test_heldout_before_freeze_fails(demo, tmp_path):
    def f(m, d):
        m["freeze"]["frozen_at"] = "2026-12-11T00:00:00+00:00"
    assert "held-out sessions recorded after the freeze" in failed(mutated(demo, tmp_path, f))


def test_missing_after_calibration_fails(demo, tmp_path):
    def f(m, d):
        m["calibration"] = [c for c in m["calibration"] if c["phase"] == "before"]
    assert "calibration before and after" in failed(mutated(demo, tmp_path, f))


def test_altered_trial_file_fails_hash(demo, tmp_path):
    def f(m, d):
        p = d / m["trials"][0]["file"]
        p.write_text(p.read_text() + "\n")
    assert "trial file hashes match manifest" in failed(mutated(demo, tmp_path, f))


def test_too_few_usable_trials_fails(demo, tmp_path):
    def f(m, d):
        for t in m["trials"][:20]:
            t["usable"] = False
    r = failed(mutated(demo, tmp_path, f))
    assert "usable trials >= 100" in r


def test_noise_far_from_declared_fails(demo, tmp_path):
    def f(m, d):
        m["sensors"][0]["declared_noise_std"] = 0.01
    assert any(c.startswith("measured rest noise") for c in failed(mutated(demo, tmp_path, f)))


def test_thin_condition_fails(demo, tmp_path):
    def f(m, d):
        keep = []
        for t in m["trials"]:
            if t["spring_config"] == "S1" and t["mass_config"] == "M1" and t["repeat"] >= 4:
                t["usable"] = False
            keep.append(t)
        m["trials"] = keep
    assert any(c.startswith("every condition has") for c in failed(mutated(demo, tmp_path, f)))


def test_missing_manifest_fails(tmp_path):
    r = rig_validate.run(tmp_path)
    assert r["structural_pass"] is False
