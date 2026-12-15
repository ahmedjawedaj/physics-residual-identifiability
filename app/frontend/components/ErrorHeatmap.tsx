"use client";
import { useRef } from "react";

/** |model − reference| position error for every node (rows) and frame (columns). Click a cell to select that node and moment. */
export default function ErrorHeatmap({ field, time, frame, node, onPick }: { field: number[][]; time: number[]; frame: number; node: number; onPick: (frame: number, node: number) => void }) {
  const down = useRef(false);
  const n = field.length, m = field[0]?.length ?? 0, W = 640, L = 52, R = 10, row = 17, H = m * row + 22, plotW = W - L - R;
  const max = Math.max(1e-12, ...field.flatMap(r => r.map(Math.abs)));
  const cw = plotW / Math.max(1, n);
  const color = (v: number) => { const t = Math.sqrt(Math.min(1, Math.abs(v) / max)); return `rgb(${Math.round(16 + 226 * t)},${Math.round(36 + 150 * t)},${Math.round(48 + 66 * t * (1 - t) * 2)})`; };
  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect(), px = ((e.clientX - rect.left) / rect.width) * W, py = ((e.clientY - rect.top) / rect.height) * H;
    onPick(Math.max(0, Math.min(n - 1, Math.floor((px - L) / cw))), Math.max(0, Math.min(m - 1, Math.floor((py - 3) / row))));
  };
  return (
    <figure className="sync-chart" data-testid="error-heatmap">
      <figcaption><span className="chart-title">Position error by node and time <small>|model − reference|</small></span><span className="chart-legend"><span><i style={{ background: color(max) }} />max {max.toExponential(2)} (colour is √ scaled)</span></span></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Heat map of absolute position error. Click a cell to select a node and time."
        onPointerDown={e => { down.current = true; e.currentTarget.setPointerCapture(e.pointerId); pick(e); }} onPointerMove={e => { if (down.current) pick(e); }} onPointerUp={() => { down.current = false; }} onPointerCancel={() => { down.current = false; }}>
        {Array.from({ length: m }, (_, j) => <g key={j}>
          <text x={L - 8} y={3 + j * row + row / 2 + 3} textAnchor="end" className={`axis-text ${j === node ? "axis-selected" : ""}`}>n{j + 1}</text>
          {field.map((r, i) => <rect key={i} x={L + i * cw} y={3 + j * row} width={cw + 0.4} height={row - 2} fill={color(r[j])} />)}
        </g>)}
        <rect x={L} y={3 + node * row - 1} width={plotW} height={row} fill="none" className="heat-select" />
        <line x1={L + (frame + 0.5) * cw} x2={L + (frame + 0.5) * cw} y1={0} y2={m * row + 4} className="cursor-line" />
        {[0, 0.5, 1].map(f => { const i = Math.round(f * (n - 1)); return <text key={f} x={L + (i + 0.5) * cw} y={H - 4} textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"} className="axis-text">{(time[i] ?? 0).toFixed(2)} s</text>; })}
      </svg>
    </figure>
  );
}
