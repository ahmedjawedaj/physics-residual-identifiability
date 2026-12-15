/** Pure helpers for the gauge lab. Everything shown is derived from the stored payloads, nothing is invented here. */
import type { P22Cell, P22Lab, P22Test } from "./api";

export const K_INITS = [0.3, 0.7, 1.0, 1.5];
export const METHODS: Record<"base" | "tuned", string[]> = { base: ["M2", "M4", "M5"], tuned: ["M2", "M5"] };

export function cellSeries(cells: P22Cell[], setting: string, regime: string, method: string): P22Cell[] {
  return cells.filter(c => c.setting === setting && c.regime === regime && c.method === method).sort((a, b) => a.k_init - b.k_init);
}

/** Ordinary least squares slope of y on x. */
export function olsSlope(xs: number[], ys: number[]): number {
  const n = xs.length, mx = xs.reduce((s, v) => s + v, 0) / n, my = ys.reduce((s, v) => s + v, 0) / n;
  let num = 0, den = 0;
  xs.forEach((x, i) => { num += (x - mx) * (ys[i] - my); den += (x - mx) ** 2; });
  return den === 0 ? NaN : num / den;
}

/** How strongly fitted k follows its starting value. 1 means fitted k is the starting value, 0 means the data decide. */
export function initDependence(cells: P22Cell[], setting: string, regime: string, method: string): number {
  const s = cellSeries(cells, setting, regime, method);
  return olsSlope(s.map(c => c.k_init), s.map(c => c.fitted_k));
}

export type KnockoutPoint = { scale: number; rmse: number; factor: number };
/** Knockout curve with each point as a multiple of the unscaled (scale 1) error. */
export function knockoutCurve(lab: P22Lab): KnockoutPoint[] {
  const i1 = lab.knockout_scales.indexOf(1);
  const base = lab.geometric_mean_knockout_rmse50[i1];
  return lab.knockout_scales.map((scale, i) => ({ scale, rmse: lab.geometric_mean_knockout_rmse50[i], factor: lab.geometric_mean_knockout_rmse50[i] / base }));
}

export function verdictFor(slope: number): "follows the starting value" | "partly set by data" | "set by data" {
  if (!Number.isFinite(slope)) return "partly set by data";
  const a = Math.abs(slope);
  return a > 0.6 ? "follows the starting value" : a > 0.1 ? "partly set by data" : "set by data";
}

export type TestRow = { label: string; diff: string; lower: string; holm: string; result: string; exploratory: boolean };
export function testRows(tests: P22Test[], exploratory: boolean): TestRow[] {
  return tests.map(t => ({ label: t.test, diff: Math.abs(t.mean_difference) < 1e-3 && t.mean_difference !== 0 ? t.mean_difference.toExponential(2) : t.mean_difference.toFixed(3), lower: `${t.first_lower_in_draws} / ${t.of_draws}`, holm: t.p_holm.toFixed(4), result: t.result, exploratory }));
}

/** Log-scale position of a value, used by the SVG charts. */
export function logY(v: number, lo: number, hi: number, h: number): number {
  const a = Math.log10(lo), b = Math.log10(hi);
  return h - ((Math.log10(Math.max(v, lo)) - a) / (b - a)) * h;
}
export function linY(v: number, lo: number, hi: number, h: number): number { return h - ((v - lo) / (hi - lo)) * h; }

export const MULTS = [1, 3, 10, 30, 100];
export type DoseRow = { mult: number; m2: number; m5: number };
/** Slope of fitted k on starting k against the k learning rate multiplier, for one regime. */
export function doseRows(table: Record<string, { mean_slope_fitted_k_on_k_init: number }>, regime: string): DoseRow[] {
  return MULTS.map(m => ({ mult: m, m2: table[`${regime}|M2|x${m}`]?.mean_slope_fitted_k_on_k_init ?? NaN, m5: table[`${regime}|M5|x${m}`]?.mean_slope_fitted_k_on_k_init ?? NaN }));
}
