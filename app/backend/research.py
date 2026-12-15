"""Read-only registry of frozen synthetic research studies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

ROOT = Path(__file__).resolve().parents[2]
router = APIRouter(prefix="/api/research")

# Fixed identifiers are the only accepted study selectors. No client filesystem paths.
STUDIES = {
    "phase14": ("Duffing replication", "thesis_duffing_replication14", "local synthetic Duffing"),
    "phase15": ("Graph replication", "graph_replication15", "local synthetic scalar graph"),
    "phase16": ("Graph noise and shift", "graph_noise16", "local synthetic scalar graph"),
    "phase17": ("Known-form physics challenge", "physics_challenge17", "local synthetic scalar graph"),
    "phase18": ("Shared correct-form physics comparison", "shared_physics18", "local synthetic scalar graph"),
}
LIMITS = {
    "phase14": ["Generated Duffing systems; no physical measurements or official external dataset.",
                "The correct-form mechanism knows the true type of governing terms."],
    "phase15": ["All draws share one synthetic generator family.",
                "M0 omits damping and cubic force while coefficients vary per trajectory."],
    "phase16": ["Only five independent generated draws; five wins give two-sided p = 0.0625.",
                "Noise and shifts are synthetic and do not establish real-world transfer."],
    "phase17": ["Correct-form physics knows the governing term types and uses 20 observed full states; M2 uses only the last state.",
                "This is a deliberately advantaged challenge, not an equal-information comparison or real-world validation."],
    "phase18": ["Both methods forecast from the same origin and state; the correct-form model knows the generating force terms.",
                "The parameter budgets differ and all data are synthetic full-state observations."],
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _condition(study_id: str, row: dict) -> dict:
    if study_id == "phase14":
        return {"means": row["draw_mean_rmse_position"],
                "wins": {"label": "orthogonal hybrid vs hybrid", "count": row["orth_wins"], "total": 10},
                "p_value": row["exact_two_sided_signflip_p"],
                "paired_differences": row["paired_draw_differences_orth_minus_hybrid"]}
    if study_id == "phase15":
        return {"means": row["draw_mean_by_model"],
                "wins": {"label": "M2 vs M0", "count": row["M2_wins_vs_M0"], "total": 10},
                "p_value": row["paired_exact_two_sided_signflip_p"],
                "paired_differences": row["M2_minus_M0_per_draw"]}
    if study_id == "phase16":
        return {"means": row["mean_by_model"],
                "wins": {"label": "M2 vs M0", "count": row["M2_wins"], "total": 5},
                "p_value": row["exact_two_sided_signflip_p"],
                "paired_differences": row["M2_minus_M0_by_draw"]}
    if study_id == "phase18":
        return {"means": {"M2": row["M2_mean"], "shared_correct_form": row["shared_correct_form_mean"]},
                "wins": {"label": "shared correct-form vs M2", "count": row["physics_wins"], "total": 10},
                "p_value": row["exact_two_sided_signflip_p"],
                "paired_differences": row["physics_minus_M2_per_draw"]}
    return {"means": {"M2": row["M2_mean"], "identified_correct_form": row["identified_correct_form_mean"]},
            "wins": {"label": "identified correct-form vs M2", "count": row["physical_wins"], "total": 10},
            "p_value": row["exact_two_sided_signflip_p"],
            "paired_differences": row["physical_minus_M2_per_draw"]}


def study(study_id: str) -> dict:
    if study_id not in STUDIES:
        raise HTTPException(404, "unknown research study")
    title, dirname, source = STUDIES[study_id]
    folder = ROOT / "external_bench" / dirname
    analysis_file, protocol_file = folder / "ANALYSIS.json", folder / "FROZEN_PROTOCOL.json"
    if not analysis_file.is_file() or not protocol_file.is_file():
        raise HTTPException(503, "frozen study artifacts unavailable")
    analysis = json.loads(analysis_file.read_text())
    protocol = json.loads(protocol_file.read_text())
    rows = analysis["by_condition"] if study_id == "phase15" else analysis["by_split"]
    conditions = {name: _condition(study_id, record) for name, record in rows.items()}
    primary_name = "test"
    primary = {"condition": primary_name, "metric": "position RMSE at declared forecast horizon",
               **conditions[primary_name]}
    manifests = {
        "phase14": ROOT / "evidence_release" / "phase14_15_v2" / "RESEARCH_EVIDENCE_MANIFEST.json",
        "phase15": ROOT / "evidence_release" / "phase14_15_v2" / "RESEARCH_EVIDENCE_MANIFEST.json",
        "phase17": folder / "EVIDENCE_MANIFEST.json",
        "phase18": folder / "EVIDENCE_MANIFEST.json",
    }
    manifest = manifests.get(study_id)
    count = (analysis.get("trained_checkpoints") or analysis.get("checkpoints")
             or analysis.get("checkpoint_count"))
    records = (analysis.get("evaluated_model_split_records") or analysis.get("evaluation_records")
               or analysis.get("evaluation_rows"))
    draws = analysis.get("independent_draws") or analysis.get("draws") or len(protocol.get("draws", []))
    if study_id == "phase14":
        draws = analysis["independent_draws"]
    return {"id": study_id, "title": title, "source_label": source,
            "independent_draws": draws, "trained_checkpoints": count, "evaluation_records": records,
            "primary": primary, "conditions": conditions, "limitations": LIMITS[study_id],
            "provenance": {"protocol_sha256": sha(protocol_file), "analysis_sha256": sha(analysis_file),
                           "evidence_manifest_sha256": sha(manifest) if manifest and manifest.is_file() else None,
                           "evidence_status": "manifest_recorded_not_reverified_at_request" if manifest and manifest.is_file()
                           else "no_full_manifest"}}


@router.get("/studies")
def list_studies():
    return {"studies": [{k: v for k, v in study(study_id).items() if k != "conditions"}
                        for study_id in STUDIES]}


@router.get("/studies/{study_id}")
def get_study(study_id: str):
    return study(study_id)


ORIGINAL_MODELS = ("M0", "M1", "M2", "M3", "M4")
ORIGINAL_NOTES = {
    "R0": "Known physics is complete. Fitted k should be close to the generator value.",
    "R1": "The known law omits damping, so the model must absorb it elsewhere.",
    "R2": "The generator has a cubic term, so no single linear k is the right target. Compare fitted k with the "
          "projected stiffness, not with 1.0, and remember that a flexible residual can absorb a linear part.",
    "R3": "Effective stiffness is 1.30 but the split between known and learned terms is exactly confounded: "
          "two different decompositions give identical trajectories.",
}


@router.get("/original/{regime}")
def original_study(regime: str):
    """Frozen original R0-R3 results: three optimizer seeds, 40 held-out test trajectories per row."""
    from e2lab.physics import REGIMES  # local import keeps this module light for the other routes
    if regime not in REGIMES:
        raise HTTPException(404, "unknown regime")
    evaluation_file = ROOT / "results" / "evaluation.json"
    manifest_file = ROOT / "results" / "run_manifest.json"
    aggregates_file = ROOT / "results" / "aggregates.json"
    if not (evaluation_file.is_file() and manifest_file.is_file() and aggregates_file.is_file()):
        raise HTTPException(503, "frozen original results unavailable")
    manifest = json.loads(manifest_file.read_text())
    actual = sha(evaluation_file)
    if actual != manifest["evaluation_sha256"]:
        raise HTTPException(409, "evaluation.json no longer matches the frozen run manifest")
    rows = [r for r in json.loads(evaluation_file.read_text()) if r["regime"] == regime and r["split"] == "test"]
    models = []
    for name in ORIGINAL_MODELS:
        seeds = sorted((r for r in rows if r["model"] == name), key=lambda r: r["seed"])
        if not seeds:
            continue
        ks = [r["k_estimate"] for r in seeds if r["k_estimate"] is not None]
        models.append({
            "model": name,
            "seeds": [{"seed": r["seed"], "k_estimate": r["k_estimate"], "q_rmse_50": r["q_rmse_50"],
                       "q_rmse_200": r["q_rmse_200"]} for r in seeds],
            "mean_q_rmse_50": sum(r["q_rmse_50"] for r in seeds) / len(seeds),
            "mean_q_rmse_200": sum(r["q_rmse_200"] for r in seeds) / len(seeds),
            "mean_k_estimate": sum(ks) / len(ks) if ks else None})
    params = REGIMES[regime]
    projected = json.loads(aggregates_file.read_text())["analytic_proof"].get("r2_projected_stiffness")
    return {"regime": regime, "split": "test", "n_trajectories_per_row": rows[0]["n_examples"] if rows else 0,
            "metric": "position RMSE over the first 50 and 200 rollout steps, mean over seeds (position units)",
            "models": models,
            "generator": {"linear_k": params["k"], "effective_linear_k": params["k"] + params["delta_k"],
                          "damping_c": params["c"], "cubic_beta": params["beta"], "delta_k": params["delta_k"],
                          "projected_stiffness": projected if regime == "R2" else None},
            "interpretation": ORIGINAL_NOTES[regime],
            "scope": "Exploratory fixed-budget synthetic study, three optimizer seeds. Not a universal claim.",
            "provenance": {"evaluation_sha256": actual, "frozen_manifest_evaluation_sha256": manifest["evaluation_sha256"],
                           "status": "matches_frozen_run_manifest_at_request"}}


# ---------- Phase 21, official external data and D1 (read-only, hash-checked) ----------
def _read_checked(path: Path, expected_sha: str | None, label: str) -> dict:
    if not path.is_file():
        raise HTTPException(503, f"{label} unavailable")
    actual = sha(path)
    if expected_sha is not None and actual != expected_sha:
        raise HTTPException(409, f"{label} no longer matches its recorded hash")
    return {"data": json.loads(path.read_text()), "sha256": actual}


@router.get("/phase21")
def phase21():
    """Matched-budget comparison. The analysis file is checked against the hash written when it was produced."""
    base = ROOT / "runs" / "phase21" / "analysis"
    sums = base / "ANALYSIS.sha256"
    if not sums.is_file():
        raise HTTPException(503, "phase 21 analysis unavailable")
    expected = sums.read_text().split()[0]
    got = _read_checked(base / "ANALYSIS.json", expected, "phase 21 analysis")
    a = got["data"]
    primary = [{k: r[k] for k in ("metric", "regime", "first", "second", "mean_first", "mean_second", "mean_difference",
                                   "first_lower_in_draws", "of_draws", "p_raw", "p_holm", "reject_at_0.05", "per_draw_difference")}
               for r in a["primary_core_seeds"]]
    iters = {k: v for k, v in a["ablations"].items() if "iterations" in k or k.endswith("|base")}
    return {"id": "MATCHED_BUDGET21", "scope": "ten local synthetic data draws, one mechanism family, common 180-iteration budget",
            "primary": primary, "primary_rejections": sum(r["reject_at_0.05"] for r in primary),
            "sensitivity_rejections": sum(r["reject_at_0.05"] for r in a["primary_sensitivity_all_seeds"]),
            "iteration_ablation": iters, "failed_jobs": len(a["failed_jobs"]),
            "limitations": ["Ten draws give a smallest exact two-sided p of 0.00195.",
                            "Statements hold at the common 180-iteration budget. The ablation shows large budget effects for M4 in R2.",
                            "Everything outside the 14 primary tests is exploratory."],
            "provenance": {"analysis_sha256": got["sha256"], "protocol_sha256": sha(ROOT / "runs" / "phase21" / "FROZEN_PROTOCOL.json"),
                           "status": "matches_hash_written_at_analysis_time"}}


@router.get("/official")
def official():
    """Official external data results. NRI is official-code-generated data with no published data hash."""
    stu = _read_checked(ROOT / "external_sources" / "stuttgart_official" / "OFFICIAL_RESULTS_SUMMARY.json", None, "Stuttgart summary")
    nri = _read_checked(ROOT / "external_bench" / "official_checkpoints" / "OFFICIAL_RESULTS_SUMMARY.json", None, "NRI summary")
    return {"stuttgart": {"source": stu["data"]["source"], "id_test": stu["data"]["id_test"], "ood_macro_mean": stu["data"]["ood_macro_mean"],
                          "rank_id": stu["data"]["rank_id"], "rank_ood_macro": stu["data"]["rank_ood_macro"],
                          "claim_limits": stu["data"]["claim_limits"], "sha256": stu["sha256"],
                          "review_status": "split mapping checked by an agent on 2026-12-08, a project member should confirm"},
            "nri": {"source": nri["data"]["source"], "caveat": nri["data"]["caveat"], "variants": nri["data"]["variants"],
                    "true_spring_coefficient": nri["data"]["true_spring_coefficient"], "claim_limits": nri["data"]["claim_limits"],
                    "sha256": nri["sha256"]}}


@router.get("/d1")
def d1_summary():
    """D1 coverage dataset manifest and its checks. Shard hashes are not recomputed per request."""
    got = _read_checked(ROOT / "runs" / "D1" / "MANIFEST.json", None, "D1 manifest")
    m = got["data"]
    return {"id": "D1_COVERAGE22_V1", "checks": m["checks"], "shard_files": len(m["files_sha256"]),
            "protocol_sha256": m["protocol_sha256"], "manifest_sha256": got["sha256"],
            "note": "Locally generated synthetic data. Run `python -m e2lab.coverage22 verify --root .` to recheck the shard hashes."}


# ---------- Phase 22, gauge freedom and gauge fixing (read-only, hash-checked) ----------
P22 = ROOT / "runs" / "phase22"
P22_REGIMES = ("R1", "R2")
P22_METHODS = {"base": ("M2", "M4", "M5"), "tuned": ("M2", "M5")}
P22_LIMITS = [
    "One synthetic family: scalar springs on graphs, locally generated. Not external, measured or independently reproduced.",
    "Ten data draws. The exact sign-flip test cannot go below p = 0.00195, so Holm over many tests loses power. The 26 confirmatory tests all reach 0.0508 under one family, so they are only separable because they were registered in four families.",
    "Only the base families FB, FC, FE and FD are confirmatory. Arms G, H, N, K, S, L, P, Z and F are exploratory and were added after earlier results were seen.",
    "M5 zeroes the residual slope at the origin only. It does not stop the residual carrying stiffness away from d = 0, so the origin index reads about 0 for M5 even when the data-weighted index does not. Only hidden width 16 was tested.",
    "In M5 the known term k carries the total tangent stiffness at the origin. In R3 that is 1.30, not the nominal 1.0, so M5 k is the total, not the known-physics constant.",
    "A faster k learning rate also moves M2 toward the same stiffness. At large multipliers the dependence on the starting value shrinks for M2 too. The data fix only k plus the residual slope, the optimiser dynamics decide the split.",
    "The k learning rate multiplier of 10 was chosen after seeing base results. Arm F tests it on fresh seeds. In R1 M5 ties or is worse than M2 there, and in R2 it is lower on the test split for all five seeds.",
    "Each cell uses one optimiser seed per draw (FE averages two). Arms S and F pool seeds inside each draw, so their p values hold for those seeds only, and a seed-level test over five seeds cannot go below 0.0625. Single-seed forecast differences in arms K, Z and G are within the seed spread seen in arm F.",
    "Arms G, FE, S and F use k_init 0.7. Arms H and N were run at the base optimiser only. None of the 48 noise tests is below 0.05 after Holm. The adversarial review of this study was done by a second language model and is not independent human review.",
]


def _checked(name: str) -> dict:
    base = P22 / "analysis"
    sums = base / f"{name}.sha256"
    if not sums.is_file():
        raise HTTPException(503, f"phase 22 {name} unavailable")
    return _read_checked(base / f"{name}.json", sums.read_text().split()[0], f"phase 22 {name}")


def _rows(tests: list, keep=("test", "mean_difference", "first_lower_in_draws", "of_draws", "p_raw", "p_holm", "result")) -> list:
    return [{k: t[k] for k in keep if k in t} for t in tests]


def _lab_means(cases: list) -> list:
    """Mean over the ten draws for every (setting, regime, method, k_init) cell of the gauge lab table."""
    cells: dict = {}
    for c in cases:
        cells.setdefault((c["setting"], c["regime"], c["method"], c["k_init"]), []).append(c)
    out = []
    for (setting, regime, method, k_init), rows in cells.items():
        n = len(rows)
        out.append({"setting": setting, "regime": regime, "method": method, "k_init": k_init, "n_draws": n,
                    **{key: sum(r[key] for r in rows) / n for key in ("fitted_k", "k_eff", "residual_slope", "hidden_stiffness_index", "projected_residual_slope", "data_weighted_hidden_stiffness_index", "residual_force_share", "rmse50")}})
    return out


@router.get("/phase22")
def phase22():
    """Gauge freedom study. Every file is checked against the hash written when it was produced."""
    a = _checked("ANALYSIS")
    e = _checked("ANALYSIS_EXT")
    lab = _checked("GAUGE_LAB")
    pa, pe = a["data"], e["data"]
    fb = pa["FB_init_dependence"]
    return {"id": "PHASE22_GAUGE_V1", "scope": "synthetic scalar spring graph, ten local data draws, one optimiser seed per cell unless stated",
            "confirmatory": {
                "FB_init_dependence": _rows(fb["tests"]),
                "FC_data_efficiency": _rows(pa["FC_data_efficiency"]["tests"]),
                "FE_gauge_fix": _rows(pa["FE_gauge_fix"]["tests"]),
                "FD_knockout_phase21": _rows(pa["FD_knockout_phase21"]["tests"]),
                "fitted_k_by_k_init": {key: v["mean_fitted_k_by_k_init"] for key, v in fb["detail"].items()}},
            "exploratory": {
                "status": pe["status"],
                "tuned_fitted_k_by_k_init": pe["K_tuned_gauge_check"]["detail"],
                "K_slopes_and_forecast": _rows(pe["K_tuned_gauge_check"]["tests_exploratory"]),
                "S_seed_stability": _rows(pe["S_seed_stability"]["tests_exploratory"]),
                "G_m5_optimisation": _rows(pe["G_m5_optimisation"]["tests_exploratory"]),
                "G_table": pe["G_m5_optimisation"]["table"],
                "Z_controls_R0_R3": _rows(pe["Z_controls_R0_R3"]["tests_exploratory"]),
                "Z_table": pe["Z_controls_R0_R3"]["table"],
                "F_fresh_seeds": _rows(pe["F_fresh_seeds"]["tests_exploratory"], keep=("test", "mean_difference", "first_lower_in_draws", "of_draws", "p_raw", "p_holm", "result", "between_seed_sd_of_mean_difference", "seeds_with_M5_lower_on_average", "of_seeds")),
                "L_dose_response": pe["L_multiplier_dose_response"]["table"],
                "P_penalty_sweep": pe["P_m4_penalty_sweep"]["table"],
                "H_tiny_data": _rows(pe["H_tiny_data"]["tests_exploratory"]),
                "N_noise": _rows(pe["N_noise"]["tests_exploratory"]),
                "n_tests": pe["n_exploratory_tests"]},
            "lab_means": _lab_means(lab["data"]["cases"]),
            "limitations": P22_LIMITS,
            "provenance": {"analysis_sha256": a["sha256"], "analysis_ext_sha256": e["sha256"], "gauge_lab_sha256": lab["sha256"],
                           "protocol_sha256": sha(P22 / "FROZEN_PROTOCOL.json"),
                           "amendment_a1_sha256": sha(P22 / "FROZEN_PROTOCOL_AMENDMENT_A1.json"),
                           "amendment_a2_sha256": sha(P22 / "FROZEN_PROTOCOL_AMENDMENT_A2.json"),
                           "amendment_a3_sha256": sha(P22 / "FROZEN_PROTOCOL_AMENDMENT_A3.json"),
                           "status": "matches_hash_written_at_analysis_time"}}


# ---------- Validation-selection study: penalty chosen on validation loss (read-only, hash-checked) ----------
TA_SWEEP = ROOT / "results" / "ta_validation_sweep"
TA_SCALED = ROOT / "results" / "ta_scaled_sweep"
TA_LIMITS = [
    "Exploratory. Protocol TA_VALSWEEP_V1 was hashed locally before training, with no outside timestamp, so it is a frozen protocol and not a pre-registration.",
    "One synthetic dataset per regime. The five seeds are new optimizer seeds on the same data, so they do not measure data variation.",
    "The wrong-physics threshold of 0.1 on the stiffness error is a descriptive choice made before the analysis, not a tested cut-off.",
    "Penalties tried: 0, 0.001, 0.01, 0.1 and 1. A penalty between these values was not tested.",
    "In R3 the total tangent stiffness 1.30 is what the data fix, so the stiffness error is measured against 1.30.",
    "The scale check covers R1 and R2 only, with the same five seeds and its own frozen protocol. Its scale was chosen after seeing the default-size result, and why R2 changed with scale is untested.",
]


@router.get("/ta-validation")
def ta_validation():
    """Fresh-seed sweep with the penalty chosen on validation loss. Analysis file and protocol are both hash-checked."""
    base = P22 / "analysis"
    sums = base / "TA_FEEDBACK_ANALYSIS.sha256"
    if not sums.is_file():
        raise HTTPException(503, "TA feedback analysis unavailable")
    got = _read_checked(base / "TA_FEEDBACK_ANALYSIS.json", sums.read_text().split()[0], "TA feedback analysis")
    proto = _read_checked(TA_SWEEP / "PROTOCOL.json", None, "TA sweep protocol")
    pdata = proto["data"]
    if hashlib.sha256(json.dumps(pdata["protocol"], sort_keys=True).encode()).hexdigest() != pdata["sha256"]:
        raise HTTPException(409, "TA sweep protocol no longer matches its recorded hash")
    c = got["data"]["part_c_fresh_seed_validation_sweep"]
    if c["protocol_sha256"] != pdata["sha256"]:
        raise HTTPException(409, "TA analysis was made under a different protocol")
    regimes = {}
    for reg in pdata["protocol"]["regimes"]:
        d = c[reg]
        regimes[reg] = {k: d[k] for k in (
            "fixed_penalty", "m0_mean_stiffness_error", "m0_geomean_q_rmse_50_test", "selected_by_validation_counts",
            "selected_by_test_counts_for_contrast", "validation_selected_mean_stiffness_error",
            "validation_selected_stiffness_wrong_runs", "validation_selected_beats_m0_seeds_of_5",
            "all_trained_runs_stiffness_wrong", "all_trained_runs_total", "all_trained_runs_wrong_and_beat_m0_by_split")}
    scaled = None
    dd = got["data"].get("part_d_scaled_check_r1_r2")
    if dd is not None:
        sp = _read_checked(TA_SCALED / "PROTOCOL.json", None, "TA scaled protocol")["data"]
        if hashlib.sha256(json.dumps(sp["protocol"], sort_keys=True).encode()).hexdigest() != sp["sha256"]:
            raise HTTPException(409, "TA scaled protocol no longer matches its recorded hash")
        if dd["protocol_sha256"] != sp["sha256"]:
            raise HTTPException(409, "TA scaled analysis was made under a different protocol")
        scaled = {"id": sp["protocol"]["id"], "setup": dd["setup"], "seeds": dd["seeds"], "lambdas": dd["lambdas"],
                  "protocol_sha256": sp["sha256"],
                  "regimes": {reg: {k: dd[reg][k] for k in (
                      "selected_by_validation_counts", "validation_selected_mean_stiffness_error", "validation_selected_stiffness_wrong_runs",
                      "validation_selected_beats_m0_seeds_of_5", "all_trained_runs_stiffness_wrong", "all_trained_runs_total")}
                      for reg in sp["protocol"]["regimes"]}}
    return {"scaled": scaled, "id": pdata["protocol"]["id"], "scope": "four synthetic regimes, five fresh optimizer seeds, five penalties, 120 trained models",
            "seeds": pdata["protocol"]["seeds"], "lambdas": pdata["protocol"]["lambdas"],
            "selection_rule": pdata["protocol"]["selection_rule"], "wrong_threshold": pdata["protocol"]["physics_wrong_threshold"],
            "regimes": regimes, "limitations": TA_LIMITS,
            "provenance": {"analysis_sha256": got["sha256"], "protocol_sha256": pdata["sha256"],
                           "status": "matches_hash_written_at_analysis_time"}}


@router.get("/phase22/lab")
def phase22_lab(setting: str = "base", regime: str = "R1", method: str = "M2", k_init: float = 0.7):
    """Per-draw checkpoint summaries for one cell, with the residual knockout curve. Selectors are allowlisted."""
    if setting not in P22_METHODS:
        raise HTTPException(404, "unknown setting")
    if regime not in P22_REGIMES:
        raise HTTPException(404, "unknown regime")
    if method not in P22_METHODS[setting]:
        raise HTTPException(404, "method not available in this setting")
    lab = _checked("GAUGE_LAB")
    data = lab["data"]
    if not any(abs(c["k_init"] - k_init) < 1e-9 for c in data["cases"]):
        raise HTTPException(404, "unknown k_init")
    rows = [c for c in data["cases"] if c["setting"] == setting and c["regime"] == regime and c["method"] == method and abs(c["k_init"] - k_init) < 1e-9]
    n = len(rows)
    mean = lambda key: sum(r[key] for r in rows if r[key] is not None) / n if n else None  # noqa: E731
    scales = data["knockout_scales"]
    geo = []
    for s in scales:
        key = str(float(s))
        import math
        geo.append(math.exp(sum(math.log(r["knockout_rmse50"][key]) for r in rows) / n))
    return {"setting": setting, "regime": regime, "method": method, "k_init": k_init, "n_draws": n, "truth_k": 1.0,
            "knockout_scales": scales, "knockout_metric": data["knockout_metric"],
            "geometric_mean_knockout_rmse50": geo,
            "means": {"fitted_k": mean("fitted_k"), "k_eff": mean("k_eff"), "residual_slope": mean("residual_slope"),
                      "hidden_stiffness_index": mean("hidden_stiffness_index"), "projected_residual_slope": mean("projected_residual_slope"),
                      "data_weighted_hidden_stiffness_index": mean("data_weighted_hidden_stiffness_index"), "residual_force_share": mean("residual_force_share"),
                      "rmse50": mean("rmse50")},
            "per_draw": [{"draw": r["draw"], "fitted_k": r["fitted_k"], "k_eff": r["k_eff"], "residual_slope": r["residual_slope"],
                          "hidden_stiffness_index": r["hidden_stiffness_index"], "data_weighted_hidden_stiffness_index": r["data_weighted_hidden_stiffness_index"],
                          "rmse50": r["rmse50"], "knockout_rmse50": r["knockout_rmse50"]} for r in rows],
            "hidden_stiffness_index": data["hidden_stiffness_index"], "data_weighted_hidden_stiffness_index": data["data_weighted_hidden_stiffness_index"], "provenance": {"gauge_lab_sha256": lab["sha256"]}}
