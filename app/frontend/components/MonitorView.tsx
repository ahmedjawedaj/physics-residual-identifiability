"use client";
import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { RefreshCw, ShieldAlert, TriangleAlert } from "lucide-react";
import { getMonitorAudit, getMonitorStream, getMonitorTelemetry, type Audit, type AuditRow, type Stream, type Telemetry } from "@/lib/api";
import GaugeFleet from "./GaugeFleet";
import type { Lane } from "@/lib/gauge_models";
import { auditFindings, axisFor, hybrids, log10c, msLabel, streamFindings, uptimeLabel } from "@/lib/monitor";

type Tab = "audit" | "stream" | "api";
const TABS: { id: Tab; label: string }[] = [{ id: "audit", label: "Fleet audit" }, { id: "stream", label: "Stream monitor" }, { id: "api", label: "API telemetry" }];
const f = (x: number | null | undefined, d = 3) => (typeof x === "number" && Number.isFinite(x) ? x.toFixed(d) : "n/a");

function Tile({ label, value, sub, tone, testId }: { label: string; value: string; sub?: string; tone?: "bad" | "good"; testId?: string }) {
  return <div className={`mon-tile ${tone ?? ""}`} data-testid={testId}><span>{label}</span><strong>{value}</strong>{sub && <small>{sub}</small>}</div>;
}

function Findings({ items, testId }: { items: string[]; testId: string }) {
  return <ul className="mon-findings" data-testid={testId}>{items.map(t => <li key={t}>{t}</li>)}</ul>;
}

/* ------------------------------------------------------------------ fleet audit */
function AuditPanel() {
  const [a, setA] = useState<Audit | null>(null), [err, setErr] = useState(""), [only, setOnly] = useState<"all" | "wrong" | "flagged">("all");
  useEffect(() => { let live = true; getMonitorAudit().then(v => live && setA(v)).catch(e => live && setErr(e.message)); return () => { live = false; }; }, []);
  const rows = useMemo(() => (a ? hybrids(a.rows) : []), [a]);
  if (err) return <div className="research-warning" role="alert"><TriangleAlert size={16} />{err}</div>;
  if (!a) return <div className="extras-note" data-testid="audit-loading">Auditing the checkpoints.</div>;
  const s = a.summary;
  const shown = rows.filter(r => only === "all" || (only === "wrong" ? r.reported_wrong : r.flagged));
  const W = 520, H = 250, L = 46, B = 34, pw = W - L - 14, ph = H - B - 12;
  const ax = { lo: 0.4, hi: 1.5 };
  const X = (v: number) => L + ((v - ax.lo) / (ax.hi - ax.lo)) * pw, Y = (v: number) => 12 + (1 - (v - ax.lo) / (ax.hi - ax.lo)) * ph;
  return (
    <div data-testid="audit-panel">
      <p className="extras-lead">Each trained hybrid model reports a stiffness k for its known spring. The data only fix the total, k plus the slope of the learned residual at rest. This audit reads the weights, needs no labels, and flags models where the residual holds a large share of the stiffness. The true stiffness is used only afterwards, to score the flag.</p>
      <div className="mon-tiles">
        <Tile label="Models audited" value={String(s.models)} sub={`${s.hybrids_with_k_and_residual} hybrids scored`} testId="audit-models" />
        <Tile label="Report a wrong k" value={String(s.reported_wrong)} tone="bad" sub={`error above ${s.wrong_threshold}`} testId="audit-wrong" />
        <Tile label="Flagged by the audit" value={String(s.flagged)} sub={`slope above ${s.flag_threshold}`} testId="audit-flagged" />
        <Tile label="False flags" value={String(s.false_flags)} tone={s.false_flags === 0 ? "good" : "bad"} sub={`${s.missed} wrong models missed`} testId="audit-false" />
        <Tile label="Wrong after correction" value={String(s.effective_wrong)} tone={s.effective_wrong === 0 ? "good" : "bad"} sub="k plus residual slope" testId="audit-effective" />
      </div>
      <Findings items={auditFindings(s, a.rows)} testId="audit-findings" />
      <div className="mon-grid">
        <figure className="mon-chart" data-testid="audit-scatter">
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Total stiffness against reported stiffness for each hybrid model. Points on the horizontal line at the true value are right about total stiffness. Points left of the vertical line report a wrong k.">
            {[0.5, 0.75, 1, 1.25].map(v => <g key={v}><line x1={L} x2={L + pw} y1={Y(v)} y2={Y(v)} className="grid-line" /><text x={L - 6} y={Y(v) + 3} textAnchor="end" className="axis-text">{v}</text><text x={X(v)} y={H - 18} textAnchor="middle" className="axis-text">{v}</text></g>)}
            <line x1={L} x2={L + pw} y1={Y(1)} y2={Y(1)} stroke="#f2bc72" strokeDasharray="4 4" />
            <line x1={X(1)} x2={X(1)} y1={12} y2={12 + ph} stroke="#f2bc72" strokeDasharray="4 4" />
            <text x={L + pw} y={Y(1) - 4} textAnchor="end" className="axis-text">true stiffness 1.0</text>
            {rows.map(r => <circle key={r.id} cx={X(Math.min(ax.hi, Math.max(ax.lo, r.reported_k as number)))} cy={Y(Math.min(ax.hi, Math.max(ax.lo, r.k_eff)))} r={r.flagged ? 5 : 3.5} fill={r.flagged ? "#ef8f8d" : "#4dd4dc"} fillOpacity=".8" stroke="#0c151b"><title>{`${r.id}: reported k ${f(r.reported_k)}, total ${f(r.k_eff)}, residual slope ${f(r.residual_slope)}`}</title></circle>)}
            <text x={L + pw / 2} y={H - 3} textAnchor="middle" className="axis-text">reported k (known term)</text>
            <text transform={`translate(11 ${12 + ph / 2}) rotate(-90)`} textAnchor="middle" className="axis-text">total stiffness k + slope</text>
          </svg>
          <figcaption>Red: flagged by the audit. Cyan: not flagged. Regime R3 has true stiffness 1.3 and is drawn against the same 1.0 line, so read its rows in the table.</figcaption>
        </figure>
        <div className="mon-table-wrap">
          <div className="mon-filter" role="group" aria-label="Filter models">
            {(["all", "wrong", "flagged"] as const).map(k => <button key={k} type="button" aria-pressed={only === k} className={only === k ? "on" : ""} data-testid={`audit-filter-${k}`} onClick={() => setOnly(k)}>{k === "all" ? "All hybrids" : k === "wrong" ? "Report wrong k" : "Flagged"}</button>)}
          </div>
          <table className="extras-table mon-table" data-testid="audit-table">
            <caption>{shown.length} models shown. Truth is the tangent stiffness of the regime.</caption>
            <thead><tr><th scope="col">Model</th><th scope="col">Reported k</th><th scope="col">Residual slope</th><th scope="col">Total</th><th scope="col">Truth</th><th scope="col">Audit</th></tr></thead>
            <tbody>{shown.map((r: AuditRow) => <tr key={r.id} className={r.flagged ? "rej" : ""}><th scope="row">{r.id}</th><td>{f(r.reported_k)}</td><td>{f(r.residual_slope)}</td><td>{f(r.k_eff)}</td><td>{f(r.tangent_stiffness, 2)}</td>
              <td>{r.flagged ? (r.reported_wrong ? "flag, correct" : "flag, false") : (r.reported_wrong ? "missed" : "clear")}</td></tr>)}</tbody>
          </table>
        </div>
      </div>
      <p className="extras-note">{a.method}. Synthetic data and locally trained checkpoints. Every checkpoint was hash-checked against the frozen manifest ({a.manifest_sha256.slice(0, 12)}…) before it was read.</p>
    </div>
  );
}

/** The two studies are audited separately. Their counts are never added together. */
function FleetPanel() {
  const [lane, setLane] = useState<Lane>("original");
  return (
    <div>
      <div className="mon-filter" role="group" aria-label="Model study">
        {([["original", "Original 60"], ["gauge", "Gauge study with M5"]] as [Lane, string][]).map(([k, t]) =>
          <button key={k} type="button" aria-pressed={lane === k} className={lane === k ? "on" : ""} data-testid={`fleet-${k}`} onClick={() => setLane(k)}>{t}</button>)}
      </div>
      {lane === "original" ? <AuditPanel /> : <GaugeFleet />}
    </div>
  );
}

/* ------------------------------------------------------------------ stream monitor */
function TrendChart({ stream, series, title, unit, testId, log = false, limit }: { stream: Stream; series: (number | null)[]; title: string; unit: string; testId: string; log?: boolean; limit?: number }) {
  const pts = stream.points, n = pts.length, W = 640, H = 150, L = 54, R = 10, T = 8, B = 22, pw = W - L - R, ph = H - T - B;
  const vals = series.map(v => (v === null ? NaN : log ? log10c(v) : v));
  const ax = axisFor([...vals, ...(limit !== undefined ? [log10c(limit)] : [])]);
  const x = (i: number) => L + (i / Math.max(1, n - 1)) * pw, y = (v: number) => T + (1 - (v - ax.lo) / (ax.hi - ax.lo || 1)) * ph;
  const firstShift = pts.findIndex(p => p.split !== "test");
  const ticks = [0, 1, 2, 3].map(k => ax.lo + ((ax.hi - ax.lo) * k) / 3);
  const path = vals.map((v, i) => (Number.isFinite(v) ? `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}` : "")).join(" ");
  return (
    <figure className="mon-trend" data-testid={testId}>
      <figcaption><span className="chart-title">{title} <small>{unit}</small></span></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title} for ${n} trajectories. The first ${firstShift} are healthy test data, the rest are shifted.`}>
        {firstShift > 0 && <rect x={x(firstShift) - pw / (2 * Math.max(1, n - 1))} y={T} width={L + pw - x(firstShift) + pw / (2 * Math.max(1, n - 1))} height={ph} fill="rgba(242,188,114,.07)" />}
        {ticks.map(t => <g key={t}><line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className="grid-line" /><text x={L - 6} y={y(t) + 3} textAnchor="end" className="axis-text">{log ? `1e${t.toFixed(1)}` : t.toFixed(2)}</text></g>)}
        {limit !== undefined && <g><line x1={L} x2={W - R} y1={y(log10c(limit))} y2={y(log10c(limit))} stroke="#ef8f8d" strokeDasharray="5 4" /><text x={W - R} y={y(log10c(limit)) - 4} textAnchor="end" className="axis-text">alarm limit</text></g>}
        <path d={path} fill="none" stroke="#4dd4dc" strokeWidth="1.8" strokeLinejoin="round" />
        {pts.map((p, i) => Number.isFinite(vals[i]) && (limit !== undefined ? p.alarm : false) ? <circle key={i} cx={x(i)} cy={y(vals[i])} r="4" fill="#ef8f8d" stroke="#0c151b" /> : null)}
        <text x={L} y={H - 5} className="axis-text">healthy test</text>
        {firstShift > 0 && <text x={x(firstShift)} y={H - 5} className="axis-text">shifted data</text>}
      </svg>
    </figure>
  );
}

function StreamPanel() {
  const [regime, setRegime] = useState("R2"), [variant, setVariant] = useState("M2"), [seed, setSeed] = useState(11), [lane, setLane] = useState<Lane>("original"), [gaugeVariant, setGaugeVariant] = useState("M5"), [draw, setDraw] = useState(301000), [shift, setShift] = useState("ood_energy");
  const [s, setS] = useState<Stream | null>(null), [err, setErr] = useState(""), [busy, setBusy] = useState(false);
  const id = useId();
  const modelId = lane === "gauge" ? `${regime}-${gaugeVariant.split("-")[0]}-d${draw}${gaugeVariant.endsWith("-k10") ? "-k10" : ""}` : `${regime}-${variant}-s${seed}`;
  /** Only the newest request may write to the screen, whether it came from a selector or from the Replay button. */
  const latest = useRef(0);
  const run = useCallback(() => {
    const mine = ++latest.current, live = () => mine === latest.current;
    setBusy(true); setErr("");
    getMonitorStream({ model_id: modelId, shift_split: shift, n: 20 }).then(v => live() && setS(v)).catch(e => { if (live()) { setErr(e.message); setS(null); } }).finally(() => live() && setBusy(false));
  }, [modelId, shift]);
  useEffect(() => { run(); return () => { latest.current++; }; }, [run]);
  const shown = s && s.model_id === modelId && s.shift_split === shift ? s : null;   // never one model's numbers under another's name
  const sel = (label: string, value: string | number, set: (v: string) => void, opts: [string, string][], tid: string) =>
    <label htmlFor={`${id}-${tid}`}>{label}<select id={`${id}-${tid}`} data-testid={tid} value={value} onChange={e => set(e.target.value)}>{opts.map(([v, t]) => <option key={v} value={v}>{t}</option>)}</select></label>;
  return (
    <div data-testid="stream-panel">
      <p className="extras-lead">A deployed model sees data it was never checked on. This monitor replays saved trajectories through a frozen checkpoint, first healthy test data and then data from a shifted split. For every trajectory it measures one-step error, 50-step forecast error and how much force the learned residual carries. The alarm limit comes from validation data only, mean plus three standard deviations of log error.</p>
      <div className="gauge-controls mon-controls" role="group" aria-label="Stream controls">
        {sel("Study", lane, v => setLane(v as Lane), [["original", "Original 60"], ["gauge", "Gauge study"]], "stream-lane")}
        {sel("Regime", regime, setRegime, [["R0", "R0 correct physics"], ["R1", "R1 damping omitted"], ["R2", "R2 cubic term"], ["R3", "R3 aligned stiffness"]], "stream-regime")}
        {lane === "gauge" ? <>
          {sel("Model", gaugeVariant, setGaugeVariant, [["M5", "M5 gauge-fixed, base"], ["M2", "M2 plain hybrid, base"], ["M4", "M4 projection penalty 0.01, base"], ["M5-k10", "M5 gauge-fixed, k rate x10"], ["M2-k10", "M2 plain hybrid, k rate x10"]], "stream-gauge-variant")}
          {sel("Data draw", draw, v => setDraw(Number(v)), Array.from({ length: 10 }, (_, i) => [String(301000 + i), String(301000 + i)] as [string, string]), "stream-draw")}
        </> : <>
        {sel("Model", variant, setVariant, [["M0", "M0 physics only"], ["M1", "M1 neural only"], ["M2", "M2 plain hybrid"], ["M3", "M3 residual penalty"], ["M4", "M4 projection penalty"]], "stream-variant")}
        {sel("Seed", seed, v => setSeed(Number(v)), [["11", "11"], ["22", "22"], ["33", "33"]], "stream-seed")}
        </>}
        {sel("Shifted data", shift, setShift, [["ood_energy", "higher energy"], ["ood_size", "larger graph"], ["ood_topology", "other topology"]], "stream-shift")}
        <button type="button" className="mon-refresh" onClick={run} disabled={busy} data-testid="stream-run"><RefreshCw size={14} />{busy ? "Reading" : "Replay"}</button>
      </div>
      {err && <div className="research-warning" role="alert"><TriangleAlert size={16} />{err}</div>}
      {!shown && !err && <div className="extras-note" data-testid="stream-loading">Replaying trajectories.</div>}
      {shown && s && <div className={busy ? "mon-busy" : ""} data-testid="stream-result" data-model-id={s.model_id}>
        <div className="mon-tiles">
          <Tile label="Healthy alarms" value={`${s.summary.false_alarms} of ${s.summary.healthy_count}`} tone={s.summary.false_alarms === 0 ? "good" : "bad"} sub="false alarms" testId="stream-false" />
          <Tile label="Shifted alarms" value={`${s.summary.detections} of ${s.summary.shifted_count}`} sub={s.summary.first_alarm_after_shift === null ? "never alarmed" : `first after ${s.summary.first_alarm_after_shift}`} testId="stream-detect" />
          <Tile label="Forecast error 50 steps" value={`${(s.summary.shifted_forecast_rmse_50 / (s.summary.healthy_forecast_rmse_50 || 1)).toFixed(1)} times`} sub="shifted over healthy" testId="stream-ratio" />
          <Tile label="Score against forecast" value={f(s.summary.z_forecast_spearman, 2)} sub="rank correlation" testId="stream-spearman" />
          <Tile label="Residual share" value={`${f(100 * s.summary.healthy_residual_share, 0)} to ${f(100 * s.summary.shifted_residual_share, 0)} percent`} sub="healthy to shifted" testId="stream-share" />
        </div>
        <Findings items={streamFindings(s.summary, s.baseline.limit_one_step_rmse)} testId="stream-findings" />
        <TrendChart stream={s} series={s.points.map(p => p.one_step_rmse)} title="One-step error per trajectory" unit="RMSE, log scale" testId="trend-onestep" log limit={s.baseline.limit_one_step_rmse} />
        <TrendChart stream={s} series={s.points.map(p => p.forecast_rmse_50)} title="50-step forecast error" unit="RMSE, log scale" testId="trend-forecast" log />
        <TrendChart stream={s} series={s.points.map(p => p.residual_share)} title="Learned share of edge force" unit="fraction" testId="trend-share" />
        <p className="extras-note">Model {s.model_id}. {s.note} Computed in {s.compute_ms} ms. Synthetic data. A shifted split here means a saved synthetic split with different energy, size or topology, not a measured fault.</p>
      </div>}
    </div>
  );
}

/* ------------------------------------------------------------------ api telemetry */
function ApiPanel() {
  const [t, setT] = useState<Telemetry | null>(null), [err, setErr] = useState("");
  const load = useCallback(() => { getMonitorTelemetry().then(v => { setT(v); setErr(""); }).catch(e => setErr(e.message)); }, []);
  useEffect(() => { load(); const h = setInterval(load, 5000); return () => clearInterval(h); }, [load]);
  if (err) return <div className="research-warning" role="alert"><TriangleAlert size={16} />{err}</div>;
  if (!t) return <div className="extras-note" data-testid="api-loading">Reading telemetry.</div>;
  const ms = t.recent.map(r => r.ms), top = Math.max(1, ...ms), W = 640, H = 90, L = 4;
  const bw = (W - 2 * L) / Math.max(1, ms.length);
  return (
    <div data-testid="api-panel">
      <p className="extras-lead">Request telemetry for this API process, collected as the screen works. Every call you make in the other views shows up here with its latency, so you can see what a trajectory run, a verification or a replay costs.</p>
      <div className="mon-tiles">
        <Tile label="Requests" value={String(t.total_requests)} sub={`up ${uptimeLabel(t.uptime_s)}`} testId="api-total" />
        <Tile label="Server errors" value={String(t.server_errors)} tone={t.server_errors === 0 ? "good" : "bad"} sub={`${(100 * t.error_rate).toFixed(1)} percent`} testId="api-errors" />
        <Tile label="Slowest route p95" value={msLabel(Math.max(0, ...t.routes.map(r => r.p95_ms ?? 0)))} sub="across routes" testId="api-p95" />
      </div>
      <figure className="mon-trend" data-testid="api-recent">
        <figcaption><span className="chart-title">Latest requests <small>height is latency, scale 0 to {msLabel(top)}</small></span></figcaption>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Latency of the last ${ms.length} requests. Slowest ${msLabel(top)}.`}>
          {ms.map((v, i) => <rect key={i} x={L + i * bw + 1} width={Math.max(1, bw - 2)} y={H - 4 - (v / top) * (H - 12)} height={(v / top) * (H - 12)} fill={t.recent[i].status >= 500 ? "#ef8f8d" : "#4dd4dc"} fillOpacity=".75"><title>{`${t.recent[i].route} ${t.recent[i].status} ${msLabel(v)}`}</title></rect>)}
        </svg>
      </figure>
      <div className="mon-table-wrap">
      <table className="extras-table mon-table" data-testid="api-table">
        <caption>Per route. In memory only: {t.scope}</caption>
        <thead><tr><th scope="col">Route</th><th scope="col">Calls</th><th scope="col">Errors</th><th scope="col">p50</th><th scope="col">p95</th><th scope="col">Max</th></tr></thead>
        <tbody>{t.routes.slice(0, 14).map(r => <tr key={`${r.method}${r.route}`}><th scope="row">{r.method} {r.route}</th><td>{r.count}</td><td>{r.errors}</td><td>{msLabel(r.p50_ms)}</td><td>{msLabel(r.p95_ms)}</td><td>{msLabel(r.max_ms)}</td></tr>)}</tbody>
      </table>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ view */
export default function MonitorView() {
  const [tab, setTab] = useState<Tab>("audit");
  const onKey = (e: React.KeyboardEvent, i: number) => {
    const next = e.key === "ArrowRight" ? (i + 1) % TABS.length : e.key === "ArrowLeft" ? (i + TABS.length - 1) % TABS.length : e.key === "Home" ? 0 : e.key === "End" ? TABS.length - 1 : -1;
    if (next >= 0) { e.preventDefault(); setTab(TABS[next].id); (document.getElementById(`mon-tab-${TABS[next].id}`) as HTMLElement | null)?.focus(); }
  };
  return (
    <main className="single-view monitor-view" data-testid="monitor-view">
      <div className="view-intro"><span className="eyebrow"><ShieldAlert size={13} /> MONITOR / LABEL-FREE AUDIT, DRIFT, TELEMETRY</span><h1>Can you trust the model, and is its data still in range?</h1>
        <p>Three checks you would run before and after a physics-plus-learning model goes into service. Everything is computed from the frozen checkpoints and saved splits, none of it from a language model.</p></div>
      <div className="mon-tabs" role="tablist" aria-label="Monitor sections">
        {TABS.map((t, i) => <button key={t.id} id={`mon-tab-${t.id}`} role="tab" type="button" aria-selected={tab === t.id} aria-controls={`mon-panel-${t.id}`} tabIndex={tab === t.id ? 0 : -1}
          className={tab === t.id ? "on" : ""} data-testid={`mon-tab-${t.id}`} onClick={() => setTab(t.id)} onKeyDown={e => onKey(e, i)}>{t.label}</button>)}
      </div>
      <section id={`mon-panel-${tab}`} role="tabpanel" aria-labelledby={`mon-tab-${tab}`} className="mon-body">
        {tab === "audit" && <FleetPanel />}{tab === "stream" && <StreamPanel />}{tab === "api" && <ApiPanel />}
      </section>
    </main>
  );
}
