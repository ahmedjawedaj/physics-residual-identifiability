"use client";
import { useMemo } from "react";
import type { Run } from "@/lib/api";
import { learnedShare, ribbonStats, shareColor } from "@/lib/ribbon";

/** One row per edge, one column per frame. Colour is the learned share of the force: cyan is the known spring, violet is the learned residual. */
export default function ForceRibbon({ run, frame, edge, onSeek, onEdge }: { run: Run; frame: number; edge: number; onSeek: (f: number) => void; onEdge: (e: number) => void }) {
  const share = useMemo(() => learnedShare(run), [run]);
  const stats = useMemo(() => ribbonStats(share), [share]);
  const frames = share.length, edges = share[0]?.length ?? 0;
  if (!frames || !edges) return null;
  const W = 1000, rowH = 16, gap = 2, H = edges * (rowH + gap), cw = W / frames;
  const pick = (ev: React.MouseEvent<SVGSVGElement>) => {
    const box = ev.currentTarget.getBoundingClientRect();
    const f = Math.min(frames - 1, Math.max(0, Math.floor(((ev.clientX - box.left) / box.width) * frames)));
    const e = Math.min(edges - 1, Math.max(0, Math.floor(((ev.clientY - box.top) / box.height) * edges)));
    onSeek(f); onEdge(e);
  };
  const [a, b] = run.trajectory.edges[stats.peakEdge] ?? [0, 0];
  const summary = `Learned share of edge force over ${frames} frames and ${edges} edges. Mean ${(stats.meanShare * 100).toFixed(1)} percent. Peak ${(stats.peakShare * 100).toFixed(1)} percent on edge ${a + 1} to ${b + 1} at frame ${stats.peakFrame}.`;
  return (
    <figure className="force-ribbon" data-testid="force-ribbon">
      <figcaption><span className="chart-title">Force ribbon <small>learned share of each edge force over time</small></span>
        <span className="ribbon-legend" aria-hidden="true"><i style={{ background: shareColor(0) }} /> known spring<i style={{ background: shareColor(1) }} /> learned residual</span></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={summary} onClick={pick} style={{ height: Math.min(180, H + 4) }}>
        {share.map((row, f) => row.map((v, e) => <rect key={`${f}-${e}`} x={f * cw} y={e * (rowH + gap)} width={cw + 0.4} height={rowH} fill={shareColor(v)} opacity={e === edge ? 1 : 0.72} />))}
        <rect x={frame * cw} y={0} width={Math.max(cw, 2)} height={H} fill="none" stroke="#f2bc72" strokeWidth={2} vectorEffect="non-scaling-stroke" />
      </svg>
      <p className="ribbon-summary" data-testid="ribbon-summary">{summary} Share is the magnitude of the residual relative to the spring term, not an accuracy measure.</p>
    </figure>
  );
}
