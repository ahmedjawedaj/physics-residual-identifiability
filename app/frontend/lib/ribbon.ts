/** Force ribbon derivations: how much of each edge force comes from the learned residual rather than the known spring term. */
import type { Run } from "./api";

/** |learned| / (|known| + |learned|), [frame][edge], 0 when both vanish. Bounded in [0, 1]. */
export function learnedShare(run: Run): number[][] {
  const { known, learned } = run.trajectory.forces;
  return known.map((row, f) => row.map((k, e) => {
    const l = Math.abs(learned[f]?.[e] ?? 0), kk = Math.abs(k), s = kk + l;
    return s < 1e-15 ? 0 : l / s;
  }));
}

export type RibbonStats = { meanShare: number; peakShare: number; peakFrame: number; peakEdge: number; byEdge: number[] };

export function ribbonStats(share: number[][]): RibbonStats {
  const edges = share[0]?.length ?? 0, byEdge = Array.from({ length: edges }, () => 0);
  let sum = 0, n = 0, peak = { v: -1, f: 0, e: 0 };
  share.forEach((row, f) => row.forEach((v, e) => { byEdge[e] += v; sum += v; n++; if (v > peak.v) peak = { v, f, e }; }));
  return { meanShare: n ? sum / n : 0, peakShare: Math.max(0, peak.v), peakFrame: peak.f, peakEdge: peak.e, byEdge: byEdge.map(x => x / Math.max(1, share.length)) };
}

/** Map a share in [0, 1] to a cyan to violet ramp (known spring dominated to learned dominated). */
export function shareColor(s: number): string {
  const t = Math.min(1, Math.max(0, s));
  const a = [77, 212, 220], b = [168, 139, 255];
  return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(",")})`;
}
