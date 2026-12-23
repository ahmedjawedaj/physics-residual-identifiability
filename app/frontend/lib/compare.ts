/** The matched-input guard for Compare. A ranking is only offered when the two runs are a controlled pair. */
import type { Run } from "./api";
import { SETTING_LABEL, laneOf } from "./gauge_models.ts";

export type Difference = { key: string; label: string; a: string; b: string; blocking: boolean };
export type Guard = {
  matched: boolean;       // every blocking input is identical
  canRank: boolean;       // matched, and both runs are verified and sealed
  differences: Difference[];
  warnings: string[];
  notes: string[];        // facts to read with the numbers, they never block a ranking
  sameModel: boolean;
  summary: string;
};

const REFERENCE_TOLERANCE = 1e-9;

function referenceIdentical(a: Run, b: Run): boolean {
  const ra = a.trajectory.reference.position, rb = b.trajectory.reference.position;
  if (ra.length !== rb.length) return false;
  for (let f = 0; f < ra.length; f++) {
    if (ra[f].length !== rb[f].length) return false;
    for (let n = 0; n < ra[f].length; n++) if (Math.abs(ra[f][n] - rb[f][n]) > REFERENCE_TOLERANCE) return false;
  }
  return true;
}

export function compareGuard(a: Run, b: Run): Guard {
  const d: Difference[] = [];
  const add = (key: string, label: string, x: string, y: string) => { if (x !== y) d.push({ key, label, a: x, b: y, blocking: true }); };
  const lane = (r: Run) => (laneOf(r) === "gauge" ? "gauge study" : "original 60");
  add("lane", "model study", lane(a), lane(b));
  add("regime", "physical regime", a.regime, b.regime);
  if (laneOf(a) === "gauge" && laneOf(b) === "gauge") add("draw", "data draw", String(a.metadata.draw), String(b.metadata.draw));
  add("split", "data split", a.metadata.split, b.metadata.split);
  add("sample", "trajectory index", String(a.metadata.sample_index), String(b.metadata.sample_index));
  add("horizon", "horizon (frames)", String(a.trajectory.time.length), String(b.trajectory.time.length));
  add("dataset", "dataset hash", a.metadata.dataset_sha256, b.metadata.dataset_sha256);
  if (!d.length && !referenceIdentical(a, b)) d.push({ key: "reference", label: "reference trajectory", a: "differs", b: "differs", blocking: true });
  const warnings: string[] = [];
  const verified = (r: Run) => r.verification?.checkpoint_matches_frozen_manifest === true;
  const sealed = (r: Run) => typeof r.record_sha256 === "string" && r.record_sha256.length === 64;
  if (!verified(a) || !verified(b)) warnings.push("At least one run is not verified against the frozen checkpoint manifest.");
  if (!sealed(a) || !sealed(b)) warnings.push("At least one run has no SHA-256 seal (legacy record).");
  if (a.run_id === b.run_id) warnings.push("Both selections are the same run.");
  const notes: string[] = [];
  const sa = a.metadata.setting, sb = b.metadata.setting;
  if (sa && sb && sa !== sb) notes.push(`Training settings differ: ${SETTING_LABEL[sa]} against ${SETTING_LABEL[sb]}. The gap mixes the model and the setting.`);
  const matched = d.length === 0;
  const canRank = matched && warnings.length === 0;
  const sameModel = a.model_id === b.model_id;
  const summary = !matched
    ? `Inputs differ (${d.map(x => x.label).join(", ")}). Treat the numbers as descriptive. No ranking is offered.`
    : canRank
      ? "Matched input: same regime, split, trajectory, horizon, dataset and reference. Differences come from the models. This is one trajectory, so it is a demonstration, not a statistical result."
      : `Inputs match but ${warnings.join(" ")} No ranking is offered.`;
  return { matched, canRank, differences: d, warnings, notes, sameModel, summary };
}

export type DeltaRow = { key: string; label: string; a: number | null; b: number | null; delta: number | null; ratio: number | null; lowerIs: "a" | "b" | "tie" | null };
const KEYS = [["position_rmse", "position RMSE"], ["velocity_rmse", "velocity RMSE"], ["joint_rmse", "joint RMSE"], ["final_position_rmse", "final position RMSE"]] as const;

/** Metric rows. `lowerIs` is only filled when the guard allows a ranking, so the UI cannot show a winner by accident. */
export function deltaRows(a: Run, b: Run, guard: Guard): DeltaRow[] {
  return KEYS.map(([key, label]) => {
    const x = a.metrics[key], y = b.metrics[key];
    const ok = Number.isFinite(x) && Number.isFinite(y);
    const delta = ok ? y - x : null, ratio = ok && x !== 0 ? y / x : null;
    let lowerIs: DeltaRow["lowerIs"] = null;
    if (guard.canRank && ok) lowerIs = x === y ? "tie" : x < y ? "a" : "b";
    return { key, label, a: ok ? x : null, b: ok ? y : null, delta, ratio, lowerIs };
  });
}
