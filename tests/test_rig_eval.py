"""Tests for the zero-shot rig evaluator. All datasets here are synthetic and labelled so.
Fast tests use a reduced plan (R0 and R1, M0 and M2, three seeds). One test runs the full 60 checkpoint plan."""
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "physical_rig"))
import rig_eval  # noqa: E402
import rig_validate  # noqa: E402
from e2lab.models import GraphDynamics  # noqa: E402

EVAL = ROOT / "physical_rig" / "rig_eval.py"
FULL_PLAN = ROOT / "physical_rig" / "analysis_plan.json"
MODEL_MANIFEST = ROOT / "results" / "run_manifest.json"


def run_eval(*args):
    return subprocess.run([sys.executable, str(EVAL), *map(str, args)], capture_output=True, text=True, cwd=ROOT)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("rig_eval_demo")
    subprocess.run([sys.executable, str(ROOT / "physical_rig" / "make_demo_rig.py"), str(out)], check=True, capture_output=True)
    return out


@pytest.fixture(scope="module")
def small_plan(tmp_path_factory):
    p = json.loads(FULL_PLAN.read_text())
    p["regimes"], p["variants"] = ["R0", "R1"], ["M0", "M2"]
    f = tmp_path_factory.mktemp("plan") / "plan_small.json"
    f.write_text(json.dumps(p))
    return f


def make_ds(demo, tmp, plan=None, physical=False, attest=True, edit=None):
    """Copy the synthetic demo. With physical=True the copy is a fully consistent relabelled demo (all gates satisfied)."""
    ds = tmp / "ds"
    shutil.copytree(demo, ds)
    m = json.loads((ds / "manifest.json").read_text())
    if physical:
        m["origin"] = "physical"
        m.pop("note", None)
        m["apparatus"]["description"] = "two coupled masses on a rail"
        m["apparatus"]["equilibrium_zeroed"] = True
        m["freeze"]["statement"] = "model set frozen before the held-out session"
        m["freeze"]["model_manifest_sha256"] = rig_eval.sha_file(MODEL_MANIFEST)
        m["freeze"]["analysis_plan_sha256"] = rig_eval.sha_file(plan or FULL_PLAN)
        if attest:
            m["attestation"] = {"recorded_by": "test", "date": "2026-12-09", "statement": "synthetic fixture used to test the pipeline"}
    if edit:
        edit(m, ds)
    (ds / "manifest.json").write_text(json.dumps(m))
    return ds


def load_report(path):
    return json.loads(Path(path).read_text())


def test_signflip_exact_values():
    p, floor, method = rig_eval.exact_signflip([1, 1, 1, 1, 1, 1])
    assert p == pytest.approx(2 / 64) and floor == pytest.approx(2 / 64) and method == "exact"
    assert rig_eval.exact_signflip([1, -1, 1, -1, 1, -1])[0] == 1.0


def test_signflip_monte_carlo_above_cap_and_nan_is_an_error():
    d = np.ones(25) * 0.01
    p, floor, method = rig_eval.exact_signflip(d)
    assert method.startswith("monte_carlo") and floor < 1e-5 and p < 0.001
    with pytest.raises(ValueError):
        rig_eval.exact_signflip([1e-3] * 17 + [float("nan")])


def test_holm_matches_hand_calculation():
    assert rig_eval.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def _m0():
    ck = torch.load(ROOT / "results" / "R0" / "M0" / "seed_11" / "model.pt", map_location="cpu", weights_only=True)
    net = GraphDynamics(ck["variant"], hidden=ck["hidden"]).eval()
    net.load_state_dict(ck["weights"])
    return net, rig_eval.Clamped(net, torch.tensor([0.0, 1.0, 1.0, 0.0]).view(1, 1, 4))


def test_scaling_and_clamping_reproduce_linear_physics_for_the_linear_prior():
    """An M0 checkpoint is a linear chain with stiffness k_fit. After scaling and wall clamping it must reproduce the exact
    linear 2-mass solution with stiffness k_fit * k_nominal (equal masses, equal springs). Shown for M0 only."""
    net, model = _m0()
    kfit = float(net.k.detach())
    sc = rig_eval.scales({"k_nominal_N_per_m": 50.0}, [0.5, 0.5], 0.02, 0.55)
    x0, dt, n = (0.02, 0.0), 0.01, 301
    pred = rig_eval.forecast_batch(model, np.array([[x0[0] / sc["L"], x0[1] / sc["L"]]]), n, [dt / sc["tau"]])[0] * sc["L"]
    truth = rig_eval.nominal_linear(dict(sc, k_wall=sc["k_wall"] * kfit, k_c=sc["k_c"] * kfit), x0, n, dt)
    assert np.max(np.abs(pred - truth)) < 1e-6
    wrong = rig_eval.nominal_linear(dict(sc, k_wall=sc["k_wall"] * kfit * 1.5, k_c=sc["k_c"] * kfit * 1.5), x0, n, dt)
    assert np.max(np.abs(pred - wrong)) > 1e-3


def test_batch_with_different_steps_per_trial_equals_single_runs():
    _, model = _m0()
    x0 = np.array([[0.5, 0.0], [0.3, 0.1], [0.55, -0.2]])
    dts = [0.02, 0.11, 0.2]  # 0.2 needs sub-stepping, 0.02 does not
    batch = rig_eval.forecast_batch(model, x0, 60, dts)
    for i in range(3):
        one = rig_eval.forecast_batch(model, x0[i:i + 1], 60, [dts[i]])[0]
        assert np.max(np.abs(batch[i] - one)) < 1e-5  # the batch uses the largest sub-step count, so small float differences remain


def test_refuses_synthetic_demo_without_flag(demo, tmp_path, small_plan):
    r = run_eval(demo, "--out", tmp_path / "o.json", "--plan", small_plan)
    assert r.returncode == 3 and "REFUSED" in r.stdout
    assert not (tmp_path / "o.json").exists()


def test_refuses_dataset_that_fails_structure(demo, tmp_path, small_plan):
    ds = make_ds(demo, tmp_path, edit=lambda m, d: m.pop("calibration"))
    r = run_eval(ds, "--out", tmp_path / "o.json", "--allow-demo", "--plan", small_plan)
    assert r.returncode == 2


def test_refuses_checkpoint_not_in_frozen_manifest(demo, tmp_path, small_plan):
    mf = json.loads(MODEL_MANIFEST.read_text())
    entry = next(c for c in mf["checkpoints"] if c["path"].replace("\\", "/").endswith("results/R1/M2/seed_22/model.pt"))
    entry["sha256"] = "0" * 64
    alt = tmp_path / "alt_manifest.json"
    alt.write_text(json.dumps(mf))
    plan = json.loads(small_plan.read_text())
    plan["model_manifest"] = str(alt)
    pf = tmp_path / "plan.json"
    pf.write_text(json.dumps(plan))
    r = run_eval(demo, "--out", tmp_path / "o.json", "--allow-demo", "--plan", pf)
    assert r.returncode == 4 and "R1/M2/seed_22" in r.stdout


def corrupt_trial(m, ds):
    t = next(t for t in m["trials"] if t["session"] == "SH")
    f = ds / t["file"]
    rows = list(csv.reader(open(f)))
    rows[200][2] = ""  # an empty cell reads as NaN, inside the analysis window
    csv.writer(open(f, "w", newline="")).writerows(rows)
    t["sha256"] = rig_validate.sha256(f)


def test_nan_in_a_heldout_trial_is_refused_not_reported_as_significant(demo, tmp_path, small_plan):
    ds = make_ds(demo, tmp_path, edit=corrupt_trial)
    r = run_eval(ds, "--out", tmp_path / "o.json", "--allow-demo", "--plan", small_plan)
    assert r.returncode == 6 and "non-finite" in r.stdout
    assert not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("name,edit,code", [
    ("freeze model hash wrong", lambda m, d: m["freeze"].update(model_manifest_sha256="0" * 64), 7),
    ("plan hash wrong", lambda m, d: m["freeze"].update(analysis_plan_sha256="0" * 64), 7),
    ("demo wording in note", lambda m, d: m.update(note="Synthetic stand-in"), 8),
    ("equilibrium not declared", lambda m, d: m["apparatus"].pop("equilibrium_zeroed"), 11),
    ("sensor unit not metres", lambda m, d: m["sensors"][0].update(unit="px"), 11),
])
def test_physical_origin_gates_refuse(demo, tmp_path, small_plan, name, edit, code):
    ds = make_ds(demo, tmp_path, plan=small_plan, physical=True, edit=edit)
    r = run_eval(ds, "--out", tmp_path / "o.json", "--plan", small_plan)
    assert r.returncode == code, name + ": " + r.stdout


def test_physical_primary_role_must_be_heldout(demo, tmp_path, small_plan):
    ds = make_ds(demo, tmp_path, plan=small_plan, physical=True)
    r = run_eval(ds, "--out", tmp_path / "o.json", "--plan", small_plan, "--roles", "dev")
    assert r.returncode == 10


def test_fully_consistent_relabelled_demo_is_flagged_by_fingerprint_and_carries_hashes(demo, tmp_path, small_plan):
    """The evaluator cannot prove origin. It must at least warn about demo fingerprints and tie the report to the files."""
    ds = make_ds(demo, tmp_path, plan=small_plan, physical=True)
    out = tmp_path / "o.json"
    r = run_eval(ds, "--out", out, "--plan", small_plan)
    assert r.returncode == 0, r.stdout + r.stderr
    rep = load_report(out)
    assert rep["evidence_class"] == "physical, attested"
    assert any("tracking_conf is exactly 1" in w for w in rep["warnings"])
    assert rep["dataset_manifest_sha256"] == rig_eval.sha_file(ds / "manifest.json")
    assert len(rep["trial_hashes_digest"]) == 64 and rep["freeze_record_matches_plan"] is True


def test_physical_without_attestation_is_not_called_attested(demo, tmp_path, small_plan):
    ds = make_ds(demo, tmp_path, plan=small_plan, physical=True, attest=False)
    out = tmp_path / "o.json"
    assert run_eval(ds, "--out", out, "--plan", small_plan).returncode == 0
    rep = load_report(out)
    assert rep["evidence_class"] == "physical, attestation missing" and rep["d4_evidence_complete"] is False


def heldout_persistence(ds):
    m = json.loads((ds / "manifest.json").read_text())
    roles = {s["id"]: s["role"] for s in m["sessions"]}
    by = {}
    for t in m["trials"]:
        if roles[t["session"]] != "heldout":
            continue
        c = rig_validate.read_trial(ds / t["file"])
        r0 = t["rest_segment"][1]
        x2 = np.array(c["x2"])
        x0 = np.mean(x2[r0 - 20:r0])
        n = int(round(3.0 / np.median(np.diff(c["t"])))) + 1
        by.setdefault("%s|%s|%.6f" % (t["spring_config"], t["mass_config"], round(t["displacement_m"], 6)), []).append(float(np.sqrt(np.mean((x2[r0:r0 + n] - x0) ** 2))))
    return {k: float(np.mean(v)) for k, v in sorted(by.items())}


def test_primary_numbers_match_hand_computation_direction_and_dev_independence(demo, tmp_path, small_plan):
    ds = make_ds(demo, tmp_path)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert run_eval(ds, "--out", a, "--allow-demo", "--plan", small_plan).returncode == 0
    assert run_eval(ds, "--out", b, "--allow-demo", "--plan", small_plan, "--include-dev").returncode == 0
    ra, rb = load_report(a), load_report(b)
    # ground truth: persistence RMSE recomputed here from the CSV files, independent of the evaluator
    truth = heldout_persistence(ds)
    got = ra["tables"]["heldout"]["persistence"]
    assert set(got) == set(truth) and len(truth) == 18
    for k in truth:
        assert got[k] == pytest.approx(truth[k], rel=1e-9)
    # held-out results do not depend on development trials
    assert ra["tables"]["heldout"] == rb["tables"]["heldout"]
    assert set(rb["tables"]) == {"heldout", "dev"} and set(ra["tables"]) == {"heldout"}
    assert ra["effective_horizon_s"]["heldout"] == pytest.approx(3.0)
    # direction: M2 beats M0 in R1 (damped) and loses in R0 (undamped), and the fields say which way
    t = {x["regime"]: x for x in ra["primary_tests"]}
    assert t["R1"]["mean_diff"] > 0 and t["R1"]["candidate_significantly_better"] and not t["R1"]["reference_significantly_better"]
    assert t["R0"]["mean_diff"] < 0 and t["R0"]["reference_significantly_better"] and not t["R0"]["candidate_significantly_better"]
    assert all(x["method"] == "exact" and x["n_conditions"] == 18 for x in t.values())


def test_full_pipeline_all_60_checkpoints_on_demo_is_stamped(demo, tmp_path):
    out = tmp_path / "o.json"
    r = run_eval(demo, "--out", out, "--allow-demo")
    assert r.returncode == 0, r.stdout + r.stderr
    rep = load_report(out)
    assert rep["evidence_class"] == rig_eval.STAMP_DEMO and rig_eval.STAMP_DEMO in rep["notes"]
    assert rep["d4_evidence_complete"] is False and rep["checkpoints_verified"] == 60
    assert rep["freeze_record_matches_model_manifest"] is False and rep["freeze_record_matches_plan"] is False
    assert [t["regime"] for t in rep["primary_tests"]] == ["R0", "R1", "R2", "R3"]
    assert len([k for k in rep["primary_mean_rmse"] if k[0] == "R"]) == 20
