/** Pure derivations from a stored run. Everything the experiment view plots comes through here so it can be tested. */
import type { Run } from "./api";

export const nodeCount = (run: Run) => run.trajectory.prediction.position[0]?.length ?? 0;
export const column = (rows: number[][], j: number) => rows.map(r => r[j] ?? 0);

/** Signed model-minus-reference error, [frame][node]. */
export function errorField(run: Run, kind: "position" | "velocity" = "position"): number[][] {
  const p = run.trajectory.prediction[kind], r = run.trajectory.reference[kind];
  return p.map((row, f) => row.map((v, n) => v - (r[f]?.[n] ?? 0)));
}

/** Root mean square over nodes, one value per frame. */
export const rmsPerFrame = (field: number[][]) => field.map(row => Math.sqrt(row.reduce((s, v) => s + v * v, 0) / Math.max(1, row.length)));

/** RMSE over every frame and node: the number the API reports as position_rmse. */
export function rmseAll(field: number[][]): number {
  let s = 0, n = 0;
  for (const row of field) for (const v of row) { s += v * v; n++; }
  return Math.sqrt(s / Math.max(1, n));
}

/** known + learned force per edge, [frame][edge]. */
export const totalForce = (run: Run) => run.trajectory.forces.known.map((row, f) => row.map((v, e) => v + (run.trajectory.forces.learned[f]?.[e] ?? 0)));

export function peak(field: number[][]): { value: number; frame: number; node: number } {
  let best = { value: 0, frame: 0, node: 0 };
  field.forEach((row, f) => row.forEach((v, n) => { if (Math.abs(v) > best.value) best = { value: Math.abs(v), frame: f, node: n }; }));
  return best;
}

export function toCsv(run: Run): string {
  const t = run.trajectory, ep = errorField(run, "position"), ev = errorField(run, "velocity");
  const lines = ["time,node,model_position,reference_position,position_error,model_velocity,reference_velocity,velocity_error"];
  t.time.forEach((time, f) => t.prediction.position[f].forEach((_, n) => lines.push([
    time, n + 1, t.prediction.position[f][n], t.reference.position[f][n], ep[f][n],
    t.prediction.velocity[f][n], t.reference.velocity[f][n], ev[f][n]].join(","))));
  return lines.join("\n") + "\n";
}

export function edgesToCsv(run: Run): string {
  const t = run.trajectory, total = totalForce(run);
  const lines = ["time,edge,from_node,to_node,known_force,learned_force,total_force"];
  t.time.forEach((time, f) => t.edges.forEach(([a, b], e) => lines.push([time, e + 1, a + 1, b + 1, t.forces.known[f][e], t.forces.learned[f][e], total[f][e]].join(","))));
  return lines.join("\n") + "\n";
}

/** Round axis bounds and tick values for a set of numbers. */
export function niceAxis(values: number[], ticks = 3): { min: number; max: number; ticks: number[] } {
  let lo = Math.min(...values), hi = Math.max(...values);
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) { lo = 0; hi = 1; }
  if (hi - lo < 1e-12) { const pad = Math.abs(hi) * 0.1 || 1; lo -= pad; hi += pad; }
  const raw = (hi - lo) / ticks, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw) ?? raw;
  const min = Math.floor(lo / step) * step, max = Math.ceil(hi / step) * step, out: number[] = [];
  for (let v = min; v <= max + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return { min, max, ticks: out };
}

export const fmtTick = (v: number) => (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e4) ? v.toExponential(0) : String(Number(v.toPrecision(3))));
