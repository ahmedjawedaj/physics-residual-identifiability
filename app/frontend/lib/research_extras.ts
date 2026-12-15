/** Row builders for the Research tab extras. Pure so the numbers shown can be tested against the payloads. */
import type { D1Summary, OfficialSummary, Phase21, TaScaled, TaValidation } from "./api";

export type D1View = { total: number; expected: number; splits: [string, number][]; overlap: number; duplicates: number; passed: boolean; flags: [string, boolean][] };

export function d1View(d: D1Summary): D1View {
  const c = d.checks as Record<string, any>;
  const splits = Object.entries((c.counts_by_split ?? {}) as Record<string, number>).sort((a, b) => b[1] - a[1]);
  const flags: [string, boolean][] = [
    ["force laws held out from training are absent from the ID splits", c.ood_force_laws_absent_from_id === true],
    ["held-out graph families are disjoint from the ID families", c.ood_graph_families_disjoint_from_id === true],
    ["public files carry no generator parameters", c.public_files_contain_no_parameters === true],
  ];
  const total = Number(c.total_trajectories ?? 0), expected = Number(c.expected_total ?? 0);
  const overlap = Number(c.initial_state_overlap_total ?? NaN), duplicates = Number(c.duplicate_ids ?? NaN);
  const passed = c.pass === true && total === expected && overlap === 0 && duplicates === 0 && splits.reduce((s, [, n]) => s + n, 0) === total;
  return { total, expected, splits, overlap, duplicates, passed, flags };
}

export type RankRow = { model: string; id: number; ood: number; idRank: number; oodRank: number };
export function stuttgartRows(o: OfficialSummary["stuttgart"]): RankRow[] {
  return Object.keys(o.id_test).map(m => ({ model: m, id: o.id_test[m], ood: o.ood_macro_mean[m], idRank: o.rank_id.indexOf(m) + 1, oodRank: o.rank_ood_macro.indexOf(m) + 1 }))
    .sort((a, b) => a.idRank - b.idRank);
}

/** The primary family is exactly the rows with a Holm p, so the count shown must equal the stored rejection total. */
export function phase21Check(p: Phase21): { rows: number; rejected: number; consistent: boolean } {
  const rejected = p.primary.filter(r => r["reject_at_0.05"]).length;
  return { rows: p.primary.length, rejected, consistent: rejected === p.primary_rejections && p.primary.length === 14 };
}

export type TaRow = { regime: string; chosen: string; stiffnessError: number; physicsRight: boolean; beatsPhysicsOnly: string; consistent: boolean };
export type TaPenaltyRow = { regime: string; penalty: string; validation: number; stiffnessError: number; forecast: number };
export type TaView = { rows: TaRow[]; penalties: TaPenaltyRow[]; noPenaltyRegimes: string[]; recoveredRegimes: string[]; seeds: number; consistent: boolean };

const SPLIT_ORDER = ["test", "ood_energy", "ood_size", "ood_topology"];

/** Counts are shown as stored. The checks here only confirm the stored pieces agree with each other. */
export function taValidationView(t: TaValidation): TaView {
  const seeds = t.seeds.length, thr = t.wrong_threshold;
  const rows: TaRow[] = [], penalties: TaPenaltyRow[] = [];
  const noPenaltyRegimes: string[] = [], recoveredRegimes: string[] = [];
  for (const [regime, d] of Object.entries(t.regimes)) {
    const picks = Object.entries(d.selected_by_validation_counts).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
    const chosen = picks.map(([l, n]) => `${Number(l) === 0 ? "plain M2" : `penalty ${l}`} × ${n}`).join(", ");
    const physicsRight = d.validation_selected_mean_stiffness_error <= thr;
    const beats = SPLIT_ORDER.map(s => d.validation_selected_beats_m0_seeds_of_5[s]);
    const allBeat = beats.every(n => n === seeds), noneBeat = beats.every(n => n === 0);
    const beatsPhysicsOnly = allBeat ? `${seeds} of ${seeds} seeds on all four splits` : noneBeat ? `0 of ${seeds} seeds on any split` : SPLIT_ORDER.map((s, i) => `${s.replace("ood_", "")} ${beats[i]}/${seeds}`).join(", ");
    const total = Object.values(d.selected_by_validation_counts).reduce((a, b) => a + b, 0);
    const consistent = total === seeds && (d.validation_selected_stiffness_wrong_runs === 0) === physicsRight
      && Object.values(d.selected_by_test_counts_for_contrast).reduce((a, b) => a + b, 0) === seeds;
    rows.push({ regime, chosen, stiffnessError: d.validation_selected_mean_stiffness_error, physicsRight, beatsPhysicsOnly, consistent });
    if ((d.selected_by_validation_counts["0.0"] ?? 0) === seeds) noPenaltyRegimes.push(regime);
    if (physicsRight) recoveredRegimes.push(regime);
    for (const key of Object.keys(d.fixed_penalty).sort((a, b) => Number(a) - Number(b))) {
      const f = d.fixed_penalty[key];
      penalties.push({ regime, penalty: Number(key) === 0 ? "0 (plain M2)" : key, validation: f.mean_validation_mse, stiffnessError: f.mean_stiffness_error, forecast: f.geomean_q_rmse_50_test });
    }
  }
  return { rows, penalties, noPenaltyRegimes, recoveredRegimes, seeds, consistent: rows.every(r => r.consistent) };
}

export type TaScaledRow = { regime: string; chosen: string; stiffnessError: number; wrongPicked: string; beatsPhysicsOnly: string };
export type TaScaledView = { rows: TaScaledRow[]; setup: string; seeds: number };

/** Scale check rows. Counts are shown as stored. */
export function taScaledView(s: TaScaled): TaScaledView {
  const seeds = s.seeds.length;
  const rows = Object.entries(s.regimes).map(([regime, d]) => {
    const picks = Object.entries(d.selected_by_validation_counts).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
    const chosen = picks.map(([l, n]) => `${Number(l) === 0 ? "plain M2" : `penalty ${l}`} × ${n}`).join(", ");
    const beats = SPLIT_ORDER.map(k => d.validation_selected_beats_m0_seeds_of_5[k]);
    const beatsPhysicsOnly = beats.every(n => n === seeds) ? `${seeds} of ${seeds} seeds on all four splits` : beats.every(n => n === 0) ? `0 of ${seeds} seeds on any split`
      : SPLIT_ORDER.map((k, i) => `${k.replace("ood_", "")} ${beats[i]}/${seeds}`).join(", ");
    return { regime, chosen, stiffnessError: d.validation_selected_mean_stiffness_error, wrongPicked: `${d.validation_selected_stiffness_wrong_runs} of ${seeds}`, beatsPhysicsOnly };
  });
  return { rows, seeds, setup: `width ${s.setup.hidden}, ${s.setup.iterations} updates, ${s.setup.n_train} training trajectories` };
}
