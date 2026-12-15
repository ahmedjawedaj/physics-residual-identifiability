import test from "node:test";
import assert from "node:assert/strict";
import { d1View, phase21Check, stuttgartRows, taValidationView, taScaledView } from "../lib/research_extras.ts";

const d1 = (over: any = {}): any => ({ id: "D1", checks: { counts_by_split: { train: 12000, test: 2000, val: 2000, ood_force: 1500, ood_graph: 1500, ood_energy: 1000 }, duplicate_ids: 0, expected_total: 20000, total_trajectories: 20000, initial_state_overlap_total: 0, ood_force_laws_absent_from_id: true, ood_graph_families_disjoint_from_id: true, public_files_contain_no_parameters: true, pass: true, ...over } });

test("D1 passes only when counts, overlap, duplicates and flags all agree", () => {
  const v = d1View(d1());
  assert.ok(v.passed);
  assert.equal(v.splits[0][0], "train");
  assert.ok(v.flags.every(([, ok]) => ok));
});

for (const [label, over] of [["a shared initial state", { initial_state_overlap_total: 1 }], ["a duplicate id", { duplicate_ids: 2 }], ["a count mismatch", { total_trajectories: 19999 }], ["a stored failure", { pass: false }]] as const) {
  test(`D1 does not pass with ${label}`, () => assert.equal(d1View(d1(over)).passed, false));
}

test("a split sum that disagrees with the total fails even if the flag says pass", () => {
  assert.equal(d1View(d1({ counts_by_split: { train: 19000 } })).passed, false);
});

test("a false leakage flag is reported as such", () => {
  assert.deepEqual(d1View(d1({ ood_force_laws_absent_from_id: false })).flags[0][1], false);
});

test("Stuttgart rows are ordered by in-distribution rank and carry both ranks", () => {
  const rows = stuttgartRows({ id_test: { a: 0.3, b: 0.2 }, ood_macro_mean: { a: 0.5, b: 0.9 }, rank_id: ["b", "a"], rank_ood_macro: ["a", "b"] } as any);
  assert.deepEqual(rows.map(r => [r.model, r.idRank, r.oodRank]), [["b", 1, 2], ["a", 2, 1]]);
});

test("Phase 21 consistency requires fourteen rows and a matching rejection total", () => {
  const rows = Array.from({ length: 14 }, (_, i) => ({ "reject_at_0.05": i < 10 }));
  assert.deepEqual(phase21Check({ primary: rows, primary_rejections: 10 } as any), { rows: 14, rejected: 10, consistent: true });
  assert.equal(phase21Check({ primary: rows, primary_rejections: 9 } as any).consistent, false);
  assert.equal(phase21Check({ primary: rows.slice(1), primary_rejections: 9 } as any).consistent, false);
});

const taRegime = (counts: Record<string, number>, err: number, beats: number, wrongRuns: number): any => ({
  fixed_penalty: { "0.0": { mean_validation_mse: 1e-8, mean_stiffness_error: err, geomean_q_rmse_50_test: 2e-3 }, "1.0": { mean_validation_mse: 1e-5, mean_stiffness_error: 0.05, geomean_q_rmse_50_test: 1e-2 } },
  m0_mean_stiffness_error: 0.06, m0_geomean_q_rmse_50_test: 0.05, selected_by_validation_counts: counts, selected_by_test_counts_for_contrast: counts,
  validation_selected_mean_stiffness_error: err, validation_selected_stiffness_wrong_runs: wrongRuns,
  validation_selected_beats_m0_seeds_of_5: { test: beats, ood_energy: beats, ood_size: beats, ood_topology: beats },
  all_trained_runs_stiffness_wrong: 10, all_trained_runs_total: 25, all_trained_runs_wrong_and_beat_m0_by_split: { test: 8 } });
const ta = (over: any = {}): any => ({ id: "TA_VALSWEEP_V1", seeds: [41, 42, 43, 44, 45], lambdas: [0, 1], wrong_threshold: 0.1,
  regimes: { R1: taRegime({ "0.0": 5, "1.0": 0 }, 0.248, 5, 5), R0: taRegime({ "0.0": 0, "1.0": 5 }, 0.0002, 0, 0), ...over } });

test("TA view: regimes where validation picks no penalty are listed and physics is judged by the threshold", () => {
  const v = taValidationView(ta());
  assert.deepEqual(v.noPenaltyRegimes, ["R1"]);
  assert.deepEqual(v.recoveredRegimes, ["R0"]);
  const r1 = v.rows.find(r => r.regime === "R1")!, r0 = v.rows.find(r => r.regime === "R0")!;
  assert.equal(r1.chosen, "plain M2 × 5");
  assert.equal(r1.physicsRight, false);
  assert.equal(r1.beatsPhysicsOnly, "5 of 5 seeds on all four splits");
  assert.equal(r0.chosen, "penalty 1.0 × 5");
  assert.equal(r0.beatsPhysicsOnly, "0 of 5 seeds on any split");
  assert.ok(v.consistent);
  assert.equal(v.penalties.length, 4);
  assert.deepEqual(v.penalties.filter(p => p.regime === "R1").map(p => p.penalty), ["0 (plain M2)", "1.0"]);
});

test("TA view: a stiffness error exactly at the threshold counts as right and above it does not", () => {
  assert.equal(taValidationView(ta({ R2: taRegime({ "0.0": 5 }, 0.1, 5, 0) })).rows.find(r => r.regime === "R2")!.physicsRight, true);
  assert.equal(taValidationView(ta({ R2: taRegime({ "0.0": 5 }, 0.1001, 5, 5) })).rows.find(r => r.regime === "R2")!.physicsRight, false);
});

test("TA view reports a disagreement when counts do not add up to the seeds or wrong-run counts contradict the error", () => {
  assert.equal(taValidationView(ta({ R2: taRegime({ "0.0": 4 }, 0.24, 5, 5) })).consistent, false);
  assert.equal(taValidationView(ta({ R2: taRegime({ "0.0": 5 }, 0.24, 5, 0) })).consistent, false);
});

test("TA view splits mixed picks and mixed beat counts into readable text", () => {
  const d = taRegime({ "0.1": 1, "1.0": 4 }, 0.0002, 5, 0); d.validation_selected_beats_m0_seeds_of_5 = { test: 1, ood_energy: 0, ood_size: 2, ood_topology: 2 };
  const row = taValidationView(ta({ R3: d })).rows.find(r => r.regime === "R3")!;
  assert.equal(row.chosen, "penalty 1.0 × 4, penalty 0.1 × 1");
  assert.equal(row.beatsPhysicsOnly, "test 1/5, energy 0/5, size 2/5, topology 2/5");
});

const scRegime = (counts: Record<string, number>, err: number, wrong: number, beats: number): any => ({
  selected_by_validation_counts: counts, validation_selected_mean_stiffness_error: err, validation_selected_stiffness_wrong_runs: wrong,
  validation_selected_beats_m0_seeds_of_5: { test: beats, ood_energy: beats, ood_size: beats, ood_topology: beats }, all_trained_runs_stiffness_wrong: 15, all_trained_runs_total: 25 });
const sc = (): any => ({ id: "TA_SCALED_V1", setup: { iterations: 720, hidden: 64, n_train: 1000 }, seeds: [41, 42, 43, 44, 45], lambdas: [0, 0.001], protocol_sha256: "x",
  regimes: { R1: scRegime({ "0.0": 5, "0.001": 0 }, 0.259, 5, 5), R2: scRegime({ "0.0": 1, "0.001": 4 }, 0.08, 1, 5) } });

test("TA scaled view: rows show the stored picks, wrong counts and the setup", () => {
  const v = taScaledView(sc());
  assert.equal(v.setup, "width 64, 720 updates, 1000 training trajectories");
  const r1 = v.rows.find(r => r.regime === "R1")!, r2 = v.rows.find(r => r.regime === "R2")!;
  assert.equal(r1.chosen, "plain M2 × 5");
  assert.equal(r1.wrongPicked, "5 of 5");
  assert.equal(r2.chosen, "penalty 0.001 × 4, plain M2 × 1");
  assert.equal(r2.wrongPicked, "1 of 5");
  assert.equal(r2.beatsPhysicsOnly, "5 of 5 seeds on all four splits");
});
