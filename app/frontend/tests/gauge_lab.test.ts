import test from "node:test";
import assert from "node:assert/strict";
import { doseRows, cellSeries, initDependence, knockoutCurve, linY, logY, olsSlope, testRows, verdictFor } from "../lib/gauge_lab.ts";

const cell = (method: string, k_init: number, fitted_k: number, setting = "base", regime = "R1"): any => ({ setting, regime, method, k_init, fitted_k, k_eff: 1, n_draws: 10 });

test("OLS slope recovers a known line and is NaN without spread", () => {
  assert.ok(Math.abs(olsSlope([0, 1, 2, 3], [1, 3, 5, 7]) - 2) < 1e-12);
  assert.ok(Number.isNaN(olsSlope([1, 1, 1], [1, 2, 3])));
});

test("a model whose fitted k equals its start has dependence 1 and follows the start", () => {
  const cells = [0.3, 0.7, 1.0, 1.5].map(k => cell("M2", k, k));
  const s = initDependence(cells, "base", "R1", "M2");
  assert.ok(Math.abs(s - 1) < 1e-12);
  assert.equal(verdictFor(s), "follows the starting value");
});

test("a constant fitted k has dependence 0 and is set by the data", () => {
  const cells = [0.3, 0.7, 1.0, 1.5].map(k => cell("M5", k, 1));
  assert.equal(initDependence(cells, "base", "R1", "M5"), 0);
  assert.equal(verdictFor(0), "set by data");
  assert.equal(verdictFor(0.34), "partly set by data");
});

test("series filtering respects setting, regime and method, and sorts by start value", () => {
  const cells = [cell("M2", 1.5, 1), cell("M2", 0.3, 0.3), cell("M2", 0.3, 9, "tuned"), cell("M2", 0.3, 9, "base", "R2"), cell("M5", 0.3, 9)];
  assert.deepEqual(cellSeries(cells, "base", "R1", "M2").map(c => c.k_init), [0.3, 1.5]);
});

test("knockout factors are relative to the scale-1 error", () => {
  const lab: any = { knockout_scales: [0, 0.5, 1, 1.5], geometric_mean_knockout_rmse50: [0.1, 0.04, 0.001, 0.03] };
  const c = knockoutCurve(lab);
  assert.equal(c[2].factor, 1);
  assert.ok(Math.abs(c[0].factor - 100) < 1e-9);
});

test("test rows keep tiny differences readable and show the draw count", () => {
  const rows = testRows([{ test: "t", mean_difference: 0.003, first_lower_in_draws: 0, of_draws: 10, p_raw: 0.002, p_holm: 0.0234, result: "rejected" }], true);
  assert.equal(rows[0].diff, "0.003");
  assert.equal(rows[0].lower, "0 / 10");
  assert.ok(rows[0].exploratory);
  assert.equal(testRows([{ test: "t", mean_difference: 0.0004, first_lower_in_draws: 1, of_draws: 10, p_raw: 1, p_holm: 1, result: "not rejected" }], false)[0].diff, "4.00e-4");
});

test("chart scales map the range ends to the plot edges", () => {
  assert.equal(linY(0.2, 0.2, 1.6, 100), 100);
  assert.equal(linY(1.6, 0.2, 1.6, 100), 0);
  assert.ok(Math.abs(logY(1e-4, 1e-4, 1e-1, 90) - 90) < 1e-9);
  assert.ok(Math.abs(logY(1e-1, 1e-4, 1e-1, 90)) < 1e-9);
});

test("dose rows follow the multiplier order and mark missing cells as NaN", () => {
  const table: any = { "R1|M2|x1": { mean_slope_fitted_k_on_k_init: 0.9 }, "R1|M5|x1": { mean_slope_fitted_k_on_k_init: 0.2 }, "R1|M2|x10": { mean_slope_fitted_k_on_k_init: 0.3 } };
  const rows = doseRows(table, "R1");
  assert.deepEqual(rows.map(r => r.mult), [1, 3, 10, 30, 100]);
  assert.equal(rows[0].m2, 0.9);
  assert.ok(Number.isNaN(rows[1].m2));
});
