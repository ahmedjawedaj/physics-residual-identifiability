"use client";
import { useRef } from "react";
import { fmtTick, niceAxis } from "@/lib/series";

export type Series = { label: string; values: number[]; color: string; dash?: string; width?: number };
const L = 52, R = 10, T = 6, B = 20;

/** Line chart whose cursor is the shared frame. Click or drag anywhere on it to seek. */
export default function SyncChart({ title, unit, time, series, frame, onSeek, height = 128, width = 640, testId, note }: {
  title: string; unit: string; time: number[]; series: Series[]; frame: number; onSeek: (frame: number) => void; height?: number; width?: number; testId?: string; note?: string;
}) {
  const down = useRef(false);
  const W = width, n = time.length, axis = niceAxis(series.flatMap(s => s.values)), plotW = W - L - R, plotH = height - T - B;
  const x = (i: number) => L + (i / Math.max(1, n - 1)) * plotW;
  const y = (v: number) => T + (1 - (v - axis.min) / (axis.max - axis.min || 1)) * plotH;
  const seek = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect(), px = ((e.clientX - rect.left) / rect.width) * W;
    onSeek(Math.max(0, Math.min(n - 1, Math.round(((px - L) / plotW) * (n - 1)))));
  };
  const path = (v: number[]) => v.map((val, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(val).toFixed(1)}`).join(" ");
  return (
    <figure className="sync-chart" data-testid={testId}>
      <figcaption>
        <span className="chart-title">{title} <small>{unit}</small></span>
        <span className="chart-legend">{series.map(s => (
          <span key={s.label}><i style={{ background: s.color }} />{s.label} <b data-testid={testId ? `${testId}-${s.label.replace(/\W+/g, "-").toLowerCase()}` : undefined}>{s.values[frame] === undefined ? "–" : s.values[frame].toExponential(2)}</b></span>
        ))}</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={`${title}. Click or drag to move the shared time cursor.`}
        onPointerDown={e => { down.current = true; e.currentTarget.setPointerCapture(e.pointerId); seek(e); }}
        onPointerMove={e => { if (down.current) seek(e); }} onPointerUp={() => { down.current = false; }} onPointerCancel={() => { down.current = false; }}>
        {axis.ticks.map(t => <g key={t}><line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className={t === 0 ? "zero-line" : "grid-line"} /><text x={L - 6} y={y(t) + 3} textAnchor="end" className="axis-text">{fmtTick(t)}</text></g>)}
        {[0, 0.5, 1].map(f => { const i = Math.round(f * (n - 1)); return <text key={f} x={x(i)} y={height - 5} textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"} className="axis-text">{(time[i] ?? 0).toFixed(2)} s</text>; })}
        {series.map(s => <path key={s.label} d={path(s.values)} fill="none" stroke={s.color} strokeWidth={s.width ?? 1.8} strokeDasharray={s.dash} strokeLinejoin="round" />)}
        <line x1={x(frame)} x2={x(frame)} y1={T} y2={T + plotH} className="cursor-line" />
        {series.map(s => s.values[frame] === undefined ? null : <circle key={`dot-${s.label}`} cx={x(frame)} cy={y(s.values[frame])} r="3" fill={s.color} />)}
      </svg>
      {note && <small className="chart-note">{note}</small>}
    </figure>
  );
}
