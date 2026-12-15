"""Phase 20 evidence: frozen protocol, integrity, recomputation, split separation and the integrator floor."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from e2lab import residual_stress20 as m

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "external_bench" / "residual_stress20"
needs_evidence = pytest.mark.skipif(not (OUT / "EVIDENCE_MANIFEST.json").exists(), reason="phase 20 evidence not present")


@needs_evidence
def test_sealed_evidence_verifies_and_recomputes():
    assert m.verify(OUT)["verified"] is True


@needs_evidence
def test_tampering_with_a_prediction_is_detected(tmp_path):
    copy = tmp_path / "p20"
    shutil.copytree(OUT, copy)
    target = next((copy / "draws").rglob("S1_cubic_0p75.npz"))
    with np.load(target) as z:
        data = {k: z[k] for k in z.files}
    data["hyb_lin"] = data["hyb_lin"] + 1e-3
    np.savez_compressed(target, **data)
    with pytest.raises(ValueError):
        m.verify(copy)


@needs_evidence
def test_protocol_was_registered_before_results_and_module_is_unchanged():
    reg = json.loads((OUT / "PREREGISTRATION.json").read_text())
    assert reg["protocol_sha256"] == m.sha(m.PROTOCOL) and reg["written_before_any_phase20_draw"] is True
    first = min((OUT / "draws" / str(d) / "RESULTS.json").stat().st_mtime for d in m.PROTOCOL["draws"])
    assert reg["registered_unix"] < first
    assert reg["module_sha256_at_registration"] == m.digest(Path(m.__file__)), "module changed after registration: record it in DEVIATIONS.md"


@needs_evidence
def test_every_draw_reported_and_failures_are_listed_not_hidden():
    analysis = json.loads((OUT / "ANALYSIS.json").read_text())
    assert analysis["draws"] == 16 and len(analysis["primary_tests"]) == 16
    assert isinstance(analysis["failures"], list)
    assert all("holm_adjusted_p" in t for t in analysis["primary_tests"])


def test_train_val_test_streams_are_distinct():
    a = m.make_split(1, "S1_cubic_0p75", "train", 3)[0]
    b = m.make_split(1, "S1_cubic_0p75", "val", 3)[0]
    c = m.make_split(1, "S1_cubic_0p75", "test", 3)[0]
    assert not np.allclose(a[0], b[0]) and not np.allclose(b[0], c[0]) and not np.allclose(a[0], c[0])
    assert np.array_equal(a, m.make_split(1, "S1_cubic_0p75", "train", 3)[0])


def test_rk4_rollout_with_true_parameters_matches_the_reference_solver():
    states, edges, _, truth = m.make_split(5, "S1_cubic_0p75", "test", 2)
    errs = []
    for s, p in zip(states, truth):
        pred = m.predict(s[None, :, 0], s[None, :, 1], edges, [p["k"], p["c"], p["beta"]], None)
        errs.append(np.max(np.abs(pred[0] - s[m.ORIGIN:, 0])))
    assert max(errs) < 1e-5


def test_zero_initialised_residual_changes_nothing():
    states, edges, _, truth = m.make_split(5, "S1_cubic_0p75", "test", 2)
    coef = [1.0, 0.1, 0.5]
    plain = m.predict(states[:, :, 0], states[:, :, 1], edges, coef, None)
    hybrid = m.predict(states[:, :, 0], states[:, :, 1], edges, coef, m.make_net())
    assert np.array_equal(plain, hybrid)


def test_exact_sign_flip_matches_hand_values():
    assert m.exact_p([1, 1, 1, 1]) == pytest.approx(2 / 16)
    assert m.exact_p([1, -1]) == 1.0
