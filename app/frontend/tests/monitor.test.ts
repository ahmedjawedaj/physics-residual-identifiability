import test from "node:test";
import assert from "node:assert/strict";
import { auditFindings, axisFor, hybrids, log10c, msLabel, streamFindings, uptimeLabel } from "../lib/monitor.ts";

const row = (id: string, variant: string, reported_k: number | null, k_eff: number, flagged: boolean, wrong: boolean | null): any =>
  ({ id, regime: "R1", variant, seed: 11, reported_k, residual_slope: (k_eff - (reported_k ?? 0)), k_eff, tangent_stiffness: 1, reported_error: reported_k === null ? null : Math.abs(reported_k - 1),
     effective_error: Math.abs(k_eff - 1), hidden_stiffness_index: 0, flagged, reported_wrong: wrong, effective_wrong: Math.abs(k_eff - 1) > 0.1, matches_frozen_manifest: true });
const summary = { models: 3, hybrids_with_k_and_residual: 2, flagged: 1, reported_wrong: 1, effective_wrong: 0, true_flags: 1, false_flags: 0, missed: 0, clear: 1, flag_threshold: 0.1, wrong_threshold: 0.1 };

test("hybrids keeps only rows with a reported k and a residual", () => {
  const rows = [row("a", "M0", 1, 1, false, false), row("b", "M1", null, 1, true, null), row("c", "M2", 0.75, 1, true, true)];
  assert.deepEqual(hybrids(rows).map(r => r.id), ["c"]);
});

test("audit findings state the counts from the summary and name the worst model", () => {
  const rows = [row("R1-M2-s11", "M2", 0.75, 0.999, true, true), row("R1-M5-s11", "M4", 1.0, 1.0, false, false)];
  const text = auditFindings(summary, rows).join(" ");
  assert.match(text, /1 of 2 hybrid checkpoints report/);
  assert.match(text, /1 of those flags are correct|1 of those flags are correct, 0 are false/);
  assert.match(text, /R1-M2-s11 reports k = 0\.750/);
  assert.ok(!/[—–;]/.test(text));
});

const ss = { healthy_count: 20, shifted_count: 20, false_alarms: 0, detections: 11, first_alarm_after_shift: 1, healthy_forecast_rmse_50: 1e-3, shifted_forecast_rmse_50: 4e-2, healthy_one_step: 5e-5, shifted_one_step: 3e-3,
  z_forecast_spearman: 0.97, shifted_residual_share: 0.32, healthy_residual_share: 0.27 };

test("stream findings report false alarms, detections and the forecast ratio", () => {
  const t = streamFindings(ss, 7.2e-4).join(" ");
  assert.match(t, /0 of 20 healthy/);
  assert.match(t, /11 of 20 shifted/);
  assert.match(t, /40\.0 times/);
  assert.match(t, /rank correlation 0\.97/);
  assert.ok(!/[—–;]/.test(t));
});

test("stream findings say plainly when nothing was detected", () => {
  const t = streamFindings({ ...ss, detections: 0, first_alarm_after_shift: null }, 1e-3).join(" ");
  assert.match(t, /No shifted trajectory raised an alarm/);
});

test("helpers behave at the edges", () => {
  assert.equal(log10c(0), -12);
  assert.deepEqual(axisFor([]), { lo: 0, hi: 1 });
  const a = axisFor([1, 3]); assert.ok(a.lo < 1 && a.hi > 3);
  assert.equal(msLabel(12.4), "12 ms"); assert.equal(msLabel(2500), "2.50 s"); assert.equal(msLabel(null), "n/a");
  assert.equal(uptimeLabel(30), "30 s"); assert.equal(uptimeLabel(600), "10 min");
});
