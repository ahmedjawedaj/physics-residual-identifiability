"""Phase 19 evidence: integrity, recomputation and honest framing of the misspecified-physics control."""
import json
from pathlib import Path

import numpy as np
import pytest

from e2lab import misspecified_physics19 as m

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "external_bench" / "misspecified_physics19"
SRC = ROOT / "external_bench" / "shared_physics18"
pytestmark = pytest.mark.skipif(not OUT.exists(), reason="phase 19 evidence not present")


def test_sealed_evidence_verifies_and_recomputes():
    assert m.verify(OUT, SRC)["verified"] is True


def test_tampering_with_a_prediction_is_detected(tmp_path):
    import shutil
    copy = tmp_path / "p19"
    shutil.copytree(OUT, copy)
    target = next((copy / "predictions").rglob("misspecified_linear.npz"))
    with np.load(target) as z:
        data = {k: z[k] for k in z.files}
    data["prediction"] = data["prediction"] + 1e-3
    np.savez_compressed(target, **data)
    with pytest.raises(ValueError):
        m.verify(copy, SRC)


def test_misspecified_fit_uses_no_cubic_term_and_preregistration_precedes_results():
    for draw in m.PROTOCOL["draws"]:
        fit = json.loads((OUT / "draws" / str(draw) / "MISSPEC_TRAINING.json").read_text())
        assert fit["chosen"]["coefficients"][2] == 0.0
    pre = json.loads((OUT / "PREREGISTRATION.json").read_text())
    assert pre["protocol"] == m.PROTOCOL and pre["written_before_any_phase19_evaluation"] is True


def test_phase18_inputs_unchanged_since_preregistration():
    pre = json.loads((OUT / "PREREGISTRATION.json").read_text())
    import hashlib
    for name, sha in pre["phase18_inputs"].items():
        assert hashlib.sha256((SRC / name).read_bytes()).hexdigest() == sha
