import test from "node:test";
import assert from "node:assert/strict";
import { drawOptions, findGauge, gaugeFindings, gaugeTests, laneOf, manifestName, methodOptions, pairOptions } from "../lib/gauge_models.ts";
import { compareGuard, deltaRows } from "../lib/compare.ts";
import { spineSteps } from "../lib/provenance.ts";
import { makeRun } from "./fixtures.ts";

const g = (regime: string, variant: string, setting: "base" | "tuned", draw: number): any =>
  ({ id: `${regime}-${variant}-d${draw}${setting === "tuned" ? "-k10" : ""}`, regime, variant, setting, draw, seed: 11 });
const fleet = ["R1", "R2"].flatMap(r => [301001, 301000].flatMap(d => [g(r, "M5", "tuned", d), g(r, "M2", "tuned", d), g(r, "M5", "base", d), g(r, "M4", "base", d), g(r, "M2", "base", d)]));
const gaugeRun = (id: string, meta: any = {}) => makeRun({ run_id: id.padEnd(32, "0"), model_id: id, regime: "R1", metadata: { family: "phase22_gauge", draw: 301000, setting: "base", variant: "M5", iterations: 180, ...meta } });

test("a run without a family is an original run, so old records keep their meaning", () => {
  assert.equal(laneOf(makeRun()), "original");
  assert.equal(manifestName(makeRun()), "frozen manifest");
  assert.equal(laneOf(gaugeRun("R1-M5-d301000")), "gauge");
  assert.equal(manifestName(gaugeRun("R1-M5-d301000")), "gauge model manifest");
});

test("method options list each method and setting once, base first", () => {
  assert.deepEqual(methodOptions(fleet, "R1").map(o => o[0]), ["M2|base", "M4|base", "M5|base", "M2|tuned", "M5|tuned"]);
  assert.deepEqual(methodOptions([], "R1"), []);
  assert.deepEqual(drawOptions(fleet), [301000, 301001]);
  assert.equal(findGauge(fleet, "R2", "M5|tuned", 301001)?.id, "R2-M5-d301001-k10");
  assert.equal(findGauge(fleet, "R2", "M4|tuned", 301001), undefined);
});

test("pair maker stays inside the study, regime and data draw", () => {
  const originals: any[] = [{ id: "R1-M2-s11", regime: "R1", variant: "M2", seed: 11 }, { id: "R2-M2-s11", regime: "R2", variant: "M2", seed: 11 }];
  assert.deepEqual(pairOptions(gaugeRun("R1-M5-d301000"), originals, fleet).map(o => o.id).sort(), ["R1-M2-d301000", "R1-M2-d301000-k10", "R1-M4-d301000", "R1-M5-d301000-k10"]);
  assert.deepEqual(pairOptions(makeRun({ regime: "R1", model_id: "R1-M4-s11" }), originals, fleet).map(o => o.id), ["R1-M2-s11"]);
});

test("compare guard never ranks an original run against a gauge run, even if every hash agrees", () => {
  const a = makeRun({ regime: "R1" }), b = gaugeRun("R1-M5-d301000");
  const guard = compareGuard(a, b);
  assert.equal(guard.canRank, false);
  assert.deepEqual(guard.differences.map(d => d.key), ["lane"]);
  assert.ok(deltaRows(a, b, guard).every(r => r.lowerIs === null));
});

test("compare guard blocks two data draws and ranks one draw", () => {
  const a = gaugeRun("R1-M5-d301000"), same = gaugeRun("R1-M2-d301000", { variant: "M2" }), other = gaugeRun("R1-M2-d301001", { variant: "M2", draw: 301001 });
  assert.equal(compareGuard(a, same).canRank, true);
  assert.deepEqual(compareGuard(a, same).notes, []);
  assert.deepEqual(compareGuard(a, other).differences.map(d => d.key), ["draw"]);
});

test("different training settings are named but do not block the comparison", () => {
  const guard = compareGuard(gaugeRun("R1-M5-d301000"), gaugeRun("R1-M5-d301000-k10", { setting: "tuned" }));
  assert.equal(guard.canRank, true);
  assert.match(guard.notes[0], /base against k rate x10/);
});

test("provenance spine names the manifest that was used", () => {
  const label = (r: any) => spineSteps(r).find(s => s.id === "checkpoint-manifest")!.label;
  assert.equal(label(makeRun()), "Frozen checkpoint manifest");
  assert.equal(label(gaugeRun("R1-M5-d301000")), "Gauge model manifest");
});

const group = (setting: string, variant: string, k: number, slope: number, rmse: number, wrong = 0): any =>
  ({ setting, regime: "R1", variant, models: 10, mean_reported_k: k, mean_residual_slope: slope, mean_k_eff: k + slope, tangent_stiffness: 1, reported_wrong: wrong, effective_wrong: 0, flagged: 0, geomean_test_position_rmse_50: rmse });

test("findings state the gain and the cost, computed from the groups", () => {
  const t = gaugeFindings([group("base", "M2", 0.76, 0.24, 1e-3), group("base", "M5", 0.99, -1e-6, 4e-3, 3), group("tuned", "M2", 0.92, 0.08, 2e-3), group("tuned", "M5", 1, 0, 1e-3)], "R1", { R1: 1.06 }).join(" ");
  assert.match(t, /M5 reports 0\.990 with 0\.000 in the residual/);
  assert.match(t, /4\.0 times that of M2/);
  assert.match(t, /costs accuracy/);
  assert.match(t, /3 of 10 base M5 models/);
  assert.match(t, /reads the residual slope only at rest.*Away from rest the residual can still/);
  assert.match(t, /one optimiser seed.*The report averages two seeds and gives 3\.5/);
  assert.match(t, /0\.5 times that of M2 with one seed\. With five fresh optimiser seeds per draw the ratio was 1\.06, a tie/);
  assert.match(t, /chosen after the base results were seen, so it is exploratory/);
  assert.match(gaugeFindings([group("tuned", "M2", 1, 0, 1e-3), group("tuned", "M5", 1, 0, 1e-3)], "R1").join(" "), /No other optimiser seeds were run/);
  assert.doesNotMatch(gaugeFindings([group("base", "M2", 0.76, 0.24, 4e-3), group("base", "M5", 0.99, 0, 1e-3)], "R1").join(" "), /costs accuracy/);
  assert.deepEqual(gaugeFindings([], "R1"), []);
});

test("provenance spine uses the backend's parity limit, so a run the server accepts is not shown as failed", () => {
  const status = (x: number) => { const r = gaugeRun("R2-M5-d301008"); r.verification.reference_parity_max_abs = x; return spineSteps(r).find(s => s.id === "reference")!.status; };
  assert.equal(status(2.04e-6), "ok");
  assert.equal(status(3e-5), "fail");
});

test("M5 tests are quoted from the stored analysis, only for the regime they cover", () => {
  const t = (test: string, d: number, low: number, result = "rejected"): any => ({ test, mean_difference: d, first_lower_in_draws: low, of_draws: 10, p_raw: 0.002, p_holm: 0.0156, result });
  const p: any = { confirmatory: { FB_init_dependence: [t("M2 R1", 0.878, 0), t("M5 R1", 0.209, 0), t("M5 R2", 0.41, 0)], FE_gauge_fix: [t("abs k error vs 1.0: M5-M2 R1", -0.238, 10), t("log position RMSE step 50: M5-M2 R1", 1.249, 0, "not rejected"), t("log position RMSE step 50: M5-M4 R1", 0.6, 0)] } };
  const r1 = gaugeTests(p, "R1");
  assert.equal(r1.length, 3);
  assert.match(r1[0].text, /Slope 0\.21 \(M2 0\.88\)/);
  assert.match(r1[1].text, /-0\.238\. M5 is lower in 10 of 10/);
  assert.match(r1[2].text, /3\.5 times.*not rejected/);
  assert.deepEqual([r1[1].rejected, r1[2].rejected], [true, false]);
  assert.deepEqual(gaugeTests(p, "R3"), []);
});
