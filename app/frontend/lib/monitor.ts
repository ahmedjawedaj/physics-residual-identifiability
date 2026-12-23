import type { AuditRow, AuditSummary, StreamSummary } from "./api";

const f = (x: number | null | undefined, d = 3) => (typeof x === "number" && Number.isFinite(x) ? x.toFixed(d) : "n/a");
const sci = (x: number | null | undefined) => (typeof x === "number" && Number.isFinite(x) ? x.toExponential(2) : "n/a");

/** Hybrids that report a known-term k and also carry a residual: the only rows where a hidden stiffness can exist. */
export const hybrids = (rows: AuditRow[]) => rows.filter(r => r.reported_k !== null && r.variant !== "M0");

/** Plain-language findings computed from the audit numbers. No model text. */
export function auditFindings(s: AuditSummary, rows: AuditRow[]): string[] {
  const out: string[] = [];
  const hs = hybrids(rows);
  out.push(`${s.reported_wrong} of ${s.hybrids_with_k_and_residual} hybrid checkpoints report a stiffness more than ${s.wrong_threshold} away from the true tangent stiffness.`);
  out.push(`Reading the weights alone, the audit flags ${s.flagged} of them (residual slope above ${s.flag_threshold}). ${s.true_flags} of those flags are correct, ${s.false_flags} are false, ${s.missed} wrong models are missed.`);
  out.push(`After adding the residual slope back, ${s.effective_wrong} of ${s.hybrids_with_k_and_residual} models are still wrong about total stiffness. The forecast is right because the stiffness is hidden in the residual, not missing.`);
  const worst = [...hs].filter(r => r.reported_wrong).sort((a, b) => (b.reported_error ?? 0) - (a.reported_error ?? 0))[0];
  if (worst) out.push(`Largest reporting error: ${worst.id} reports k = ${f(worst.reported_k)} while its total stiffness is ${f(worst.k_eff)} (true ${f(worst.tangent_stiffness, 2)}).`);
  return out;
}

export function streamFindings(s: StreamSummary, limit: number): string[] {
  const out: string[] = [];
  out.push(`The alarm limit is ${sci(limit)} one-step RMSE, set from validation data only. ${s.false_alarms} of ${s.healthy_count} healthy trajectories raised an alarm.`);
  out.push(s.detections > 0
    ? `${s.detections} of ${s.shifted_count} shifted trajectories raised an alarm${s.first_alarm_after_shift !== null ? `, the first ${s.first_alarm_after_shift === 0 ? "immediately" : `${s.first_alarm_after_shift} trajectories after the shift began`}` : ""}.`
    : `No shifted trajectory raised an alarm. For this model the one-step error does not separate the shifted data.`);
  const ratio = s.healthy_forecast_rmse_50 > 0 ? s.shifted_forecast_rmse_50 / s.healthy_forecast_rmse_50 : NaN;
  out.push(`Mean 50-step forecast error is ${sci(s.healthy_forecast_rmse_50)} on healthy data and ${sci(s.shifted_forecast_rmse_50)} on shifted data${Number.isFinite(ratio) ? ` (${ratio.toFixed(1)} times)` : ""}.`);
  if (s.z_forecast_spearman !== null) out.push(`The alarm score and the 50-step forecast error have rank correlation ${f(s.z_forecast_spearman, 2)}, so the score ${s.z_forecast_spearman >= 0.7 ? "tracks forecast damage" : s.z_forecast_spearman >= 0.3 ? "follows forecast damage only loosely" : "does not track forecast damage for this model and shift"}.`);
  out.push(`The learned residual carries ${f(100 * s.healthy_residual_share, 0)} percent of the force on healthy data and ${f(100 * s.shifted_residual_share, 0)} percent on shifted data.`);
  return out;
}

/** Log10 position of a value on a chart axis, clamped away from zero. */
export const log10c = (x: number) => Math.log10(Math.max(x, 1e-12));

export function axisFor(values: number[], pad = 0.15): { lo: number; hi: number } {
  const v = values.filter(Number.isFinite);
  if (!v.length) return { lo: 0, hi: 1 };
  const lo = Math.min(...v), hi = Math.max(...v), span = hi - lo || 1;
  return { lo: lo - span * pad, hi: hi + span * pad };
}

export const msLabel = (x: number | null | undefined) => (typeof x === "number" ? (x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${x.toFixed(x < 10 ? 1 : 0)} ms`) : "n/a");
export const uptimeLabel = (s: number) => (s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);
