/** Gauge lane helpers: the Phase 22 models (M2, M4, gauge-fixed M5) kept apart from the original 60. Pure functions, no invented numbers. */
import type { GaugeGroup, GaugeModel, Model, P22Test, Phase22, Run } from "./api";

export type Lane = "original" | "gauge";
export type Setting = GaugeModel["setting"];
export const GAUGE_FAMILY = "phase22_gauge";
export const METHOD_COLOR: Record<string, string> = { M2: "#ef8f8d", M4: "#eab778", M5: "#62dedc" };
export const SETTING_LABEL: Record<Setting, string> = { base: "base", tuned: "k rate x10" };
const METHOD_NAME: Record<string, string> = { M2: "plain hybrid", M4: "projection penalty 0.01", M5: "gauge-fixed" };

export const laneOf = (run: Run): Lane => (run.metadata.family === GAUGE_FAMILY ? "gauge" : "original");
export const manifestName = (run: Run) => (laneOf(run) === "gauge" ? "gauge model manifest" : "frozen manifest");

/** One selector value for method plus training setting, for example "M5|base". */
export const methodKey = (variant: string, setting: string) => `${variant}|${setting}`;
export const methodLabel = (variant: string, setting: Setting) => `${variant} ${METHOD_NAME[variant] ?? ""} · ${SETTING_LABEL[setting]}`;

export function methodOptions(models: GaugeModel[], regime: string): [string, string][] {
  const seen = new Map<string, string>();
  const order = (m: GaugeModel) => (m.setting === "base" ? 0 : 1);
  [...models].filter(m => m.regime === regime).sort((a, b) => order(a) - order(b) || a.variant.localeCompare(b.variant))
    .forEach(m => seen.set(methodKey(m.variant, m.setting), methodLabel(m.variant, m.setting)));
  return [...seen];
}
export const drawOptions = (models: GaugeModel[]) => [...new Set(models.map(m => m.draw))].sort((a, b) => a - b);
export const findGauge = (models: GaugeModel[], regime: string, key: string, draw: number) =>
  models.find(m => m.regime === regime && methodKey(m.variant, m.setting) === key && m.draw === draw);

/** Models that can run on exactly the same input as `run`: same regime and same lane, and in the gauge lane the same data draw. */
export function pairOptions(run: Run, originals: Model[], gauge: GaugeModel[]): { id: string; label: string }[] {
  if (laneOf(run) === "gauge") return gauge.filter(m => m.regime === run.regime && m.draw === run.metadata.draw && m.id !== run.model_id)
    .map(m => ({ id: m.id, label: methodLabel(m.variant, m.setting) }));
  return originals.filter(m => m.regime === run.regime && m.id !== run.model_id).map(m => ({ id: m.id, label: `${m.variant} · seed ${m.seed}` }));
}

const f = (x: number, d = 3) => (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d);
const times = (x: number) => `${x.toFixed(x < 10 ? 1 : 0)} times`;

/** Report section 4 averages optimiser seeds 11 and 22. The app has seed 11 only, so its ratios are close to these but not equal. */
const REPORT_RATIO: Record<string, string> = { R1: "3.5", R2: "4.0" };

/** What the ten draws of one regime say, in plain words. Every number is computed from the audit groups. */
export function gaugeFindings(groups: GaugeGroup[], regime: string, freshSeedRatio: Record<string, number> = {}): string[] {
  const g = (setting: Setting, variant: string) => groups.find(x => x.setting === setting && x.regime === regime && x.variant === variant);
  const out: string[] = [], b2 = g("base", "M2"), b5 = g("base", "M5"), t2 = g("tuned", "M2"), t5 = g("tuned", "M5");
  if (b2 && b5) {
    const ratio = b5.geomean_test_position_rmse_50 / b2.geomean_test_position_rmse_50;
    out.push(`Base setting: M2 reports a mean k of ${f(b2.mean_reported_k)} and keeps ${f(b2.mean_residual_slope)} in its residual. M5 reports ${f(b5.mean_reported_k)} with ${f(b5.mean_residual_slope)} in the residual at rest. The true stiffness at rest is ${f(b5.tangent_stiffness, 2)}.`);
    out.push(`Base setting: the 50-step forecast error of M5 is ${times(ratio)} that of M2 (one optimiser seed, geometric mean over ${b5.models} draws)${ratio > 1 ? ", so at this training budget gauge fixing costs accuracy" : ""}. ${REPORT_RATIO[regime] ? `The report averages two seeds and gives ${REPORT_RATIO[regime]}.` : "This regime is an exploratory control in the study."}`);
    out.push(b5.reported_wrong > 0
      ? `${b5.reported_wrong} of ${b5.models} base M5 models are still more than 0.1 from the true stiffness. The audit cannot flag them, because it reads the residual slope only at rest, which M5 fixes at zero. Away from rest the residual can still make up part of the missing stiffness.`
      : `No base M5 model is more than 0.1 from the true stiffness.`);
  }
  if (t2 && t5) {
    const fresh = freshSeedRatio[regime];
    const check = fresh === undefined ? "No other optimiser seeds were run for this regime."
      : `With five fresh optimiser seeds per draw the ratio was ${fresh.toFixed(2)}${Math.abs(fresh - 1) < 0.1 ? ", a tie, so do not read a gain from the single seed" : ""}.`;
    out.push(`k learning rate x10: M5 reports ${f(t5.mean_reported_k)} and M2 reports ${f(t2.mean_reported_k)}. The forecast error of M5 is ${times(t5.geomean_test_position_rmse_50 / t2.geomean_test_position_rmse_50)} that of M2 with one seed. ${check} This setting was chosen after the base results were seen, so it is exploratory.`);
  }
  return out;
}

export type GaugeTestLine = { text: string; rejected: boolean };
/** The confirmatory Phase 22 tests that involve M5 in one regime, in plain words. The report averages two optimiser seeds in the M5 against M2 tests. */
export function gaugeTests(p: Pick<Phase22, "confirmatory">, regime: string): GaugeTestLine[] {
  const verdict = (t: P22Test) => `Holm-adjusted p = ${t.p_holm.toFixed(4)}, ${t.result === "rejected" ? "rejected at 0.05" : "not rejected"}.`;
  const line = (t: P22Test, text: string) => ({ text: `${text} ${verdict(t)}`, rejected: t.result === "rejected" });
  const out: GaugeTestLine[] = [];
  const slope = p.confirmatory.FB_init_dependence.find(t => t.test === `M5 ${regime}`), slope2 = p.confirmatory.FB_init_dependence.find(t => t.test === `M2 ${regime}`);
  if (slope) out.push(line(slope, `Does the fitted k of M5 still follow its starting value? Slope ${slope.mean_difference.toFixed(2)}${slope2 ? ` (M2 ${slope2.mean_difference.toFixed(2)})` : ""}, where 0 means it does not. Smaller, but not zero.`));
  const k = p.confirmatory.FE_gauge_fix.find(t => t.test === `abs k error vs 1.0: M5-M2 ${regime}`);
  if (k) out.push(line(k, `Error of the fitted k, M5 minus M2: ${k.mean_difference.toFixed(3)}. M5 is lower in ${k.first_lower_in_draws} of ${k.of_draws} draws.`));
  const e = p.confirmatory.FE_gauge_fix.find(t => t.test === `log position RMSE step 50: M5-M2 ${regime}`);
  if (e) out.push(line(e, `Forecast error, M5 over M2, two seeds per draw: ${Math.exp(e.mean_difference).toFixed(1)} times. M5 is lower in ${e.first_lower_in_draws} of ${e.of_draws} draws.`));
  return out;
}
