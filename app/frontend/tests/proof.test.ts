import test from "node:test";
import assert from "node:assert/strict";
import { buildProof, mismatchText, observations, testLines } from "../lib/proof.ts";

const study = (best: string, k0 = 1): any => ({
  regime: "R1", n_trajectories_per_row: 40, generator: { effective_linear_k: 1, projected_stiffness: null },
  models: [{ model: "M0", mean_q_rmse_50: best === "M0" ? 0.001 : 0.05, mean_q_rmse_200: 0.1, mean_k_estimate: k0 },
           { model: "M1", mean_q_rmse_50: 0.01, mean_q_rmse_200: 0.1, mean_k_estimate: null },
           { model: "M2", mean_q_rmse_50: best === "M2" ? 0.0003 : 0.02, mean_q_rmse_200: 0.1, mean_k_estimate: 0.76 }] });
const row = (over: any = {}): any => ({ metric: "position_rmse_step50_test", regime: "R1", first: "M4", second: "M2", mean_first: 3e-4, mean_second: 1.5e-4, mean_difference: 1.7e-4, first_lower_in_draws: 0, of_draws: 10, p_raw: 0.00195, p_holm: 0.027, "reject_at_0.05": true, per_draw_difference: [], ...over });
const regimes = [{ id: "R0", physics: { k: 1, c: 0, beta: 0, delta_k: 0 } }, { id: "R1", physics: { k: 1, c: 0.15, beta: 0, delta_k: 0 } }];

test("mismatch text names exactly what the generator adds", () => {
  assert.match(mismatchText({ k: 1, c: 0, beta: 0, delta_k: 0 }), /exactly the known linear spring/);
  assert.match(mismatchText({ k: 1, c: 0.15, beta: 0, delta_k: 0 }), /damping c = 0.15/);
  assert.match(mismatchText({ k: 1, c: 0, beta: 0.25, delta_k: 0.3 }), /cubic.*extra stiffness of 0\.3 on every spring.*data fix only the sum/);
});

test("when M0 wins the lesson says no residual is needed, otherwise it reports the M0 multiple", () => {
  const steps = buildProof(regimes, { R0: study("M0"), R1: study("M2") }, [], ["a", "b"]);
  assert.equal(steps[0].best, "M0");
  assert.ok(steps[0].lessons.some(l => /already the best choice/.test(l)));
  assert.equal(steps[1].best, "M2");
  assert.ok(steps[1].lessons.some(l => /166\.7 times/.test(l)), steps[1].lessons.join("|"));
});

test("fitted k is described as a decomposition coefficient with its gap to the target", () => {
  const obs = observations(study("M2", 0.94));
  assert.ok(Math.abs(obs[0].kGap! + 0.06) < 1e-12);
  assert.equal(obs[1].kGap, null);
  const lesson = buildProof(regimes, { R0: study("M0"), R1: study("M2") }, [], ["a", "b"])[1].lessons.find(l => /Fitted k/.test(l))!;
  assert.match(lesson, /not an identified constant/);
  assert.match(lesson, /M0 1.000, M2 0.760/);
});

test("frozen-protocol tests appear only for the regime they cover and keep the Holm p", () => {
  const steps = buildProof(regimes, { R0: study("M0"), R1: study("M2") }, [row(), row({ regime: "R2" })], ["a", "b"]);
  assert.equal(steps[0].tests.length, 0);
  assert.ok(steps[0].caveats.some(c => /No frozen-protocol paired test/.test(c)));
  assert.equal(steps[1].tests.length, 1);
  assert.equal(steps[1].tests[0].pHolm, 0.027);
  assert.match(steps[1].tests[0].text, /M2 is lower on average/);
  assert.ok(steps[1].caveats.some(c => /0.00195/.test(c)));
});

test("a missing study yields an empty but valid step", () => {
  const s = buildProof(regimes, {}, [], ["a", "b"])[0];
  assert.deepEqual([s.observations.length, s.best, s.lessons.length], [0, "", 0]);
});

test("test lines state the direction from the sign of the difference", () => {
  assert.match(testLines([row({ mean_difference: -1e-5 })])[0].text, /M4 is lower on average/);
  assert.match(testLines([row({ metric: "abs_fitted_k_error_vs_1" })])[0].text, /fitted k against 1.0/);
});

test("in R3 a best M0 is explained by the aligned stiffness and not by complete physics", () => {
  const r3 = [{ id: "R3", physics: { k: 1, c: 0, beta: 0, delta_k: 0.3 } }];
  const lessons = buildProof(r3, { R3: study("M0", 1.3) }, [], ["a", "b"])[0].lessons.join(" ");
  assert.match(lessons, /refitting k absorbs it/);
  assert.doesNotMatch(lessons, /nothing missing from the physics/);
});
