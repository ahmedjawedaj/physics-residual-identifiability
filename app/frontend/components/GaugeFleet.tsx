"use client";
import { useEffect, useMemo, useState } from "react";
import { TriangleAlert } from "lucide-react";
import { getGaugeAudit, type GaugeAudit } from "@/lib/api";
import { METHOD_COLOR, SETTING_LABEL, gaugeFindings } from "@/lib/gauge_models";
import { axisFor, log10c } from "@/lib/monitor";

const REGIMES: [string, string][] = [["R0", "R0 correct physics"], ["R1", "R1 damping omitted"], ["R2", "R2 cubic term"], ["R3", "R3 aligned stiffness"]];
const f = (x: number, d = 3) => (Number.isFinite(x) ? (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d) : "n/a");

/** Label-free audit of the Phase 22 models. Shows what gauge fixing buys (k means something) next to what it costs (forecast error). */
export default function GaugeFleet() {
  const [a, setA] = useState<GaugeAudit | null>(null), [err, setErr] = useState(""), [regime, setRegime] = useState("R1");
  useEffect(() => { let live = true; getGaugeAudit().then(v => live && setA(v)).catch(e => live && setErr(e.message)); return () => { live = false; }; }, []);
  const rows = useMemo(() => (a ? a.rows.filter(r => r.regime === regime) : []), [a, regime]);
  const groups = useMemo(() => (a ? a.groups.filter(g => g.regime === regime) : []), [a, regime]);
  if (err) return <div className="research-warning" role="alert"><TriangleAlert size={16} />Gauge study: {err}</div>;
  if (!a) return <div className="extras-note" data-testid="gauge-fleet-loading">Auditing the gauge models.</div>;
  const truth = groups[0].tangent_stiffness;
  const W = 520, H = 260, L = 66, B = 36, T = 14, pw = W - L - 14, ph = H - B - T;
  const kx = axisFor([...rows.map(r => r.reported_k as number), truth], 0.08), ky = axisFor(rows.map(r => log10c(r.test_position_rmse_50)), 0.1);
  const X = (v: number) => L + ((v - kx.lo) / (kx.hi - kx.lo)) * pw, Y = (v: number) => T + (1 - (v - ky.lo) / (ky.hi - ky.lo)) * ph;
  const xt = [0, 1, 2, 3, 4].map(i => kx.lo + ((kx.hi - kx.lo) * i) / 4), yt = [0, 1, 2, 3].map(i => ky.lo + ((ky.hi - ky.lo) * i) / 3);
  const methods = ["M2", "M4", "M5"];
  return (
    <div data-testid="gauge-fleet">
      <p className="extras-lead">{a.note} <b>M5</b> removes the displacement slope of the residual at rest, so its k has to carry all of the stiffness there. Pick a regime to see what that buys and what it costs.</p>
      <div className="mon-filter" role="group" aria-label="Regime">
        {REGIMES.map(([r, t]) => <button key={r} type="button" aria-pressed={r === regime} className={r === regime ? "on" : ""} data-testid={`gauge-fleet-${r}`} onClick={() => setRegime(r)}>{t}</button>)}
      </div>
      <ul className="mon-findings" data-testid="gauge-fleet-findings">{gaugeFindings(a.groups, regime, a.fresh_seed_error_ratio).map(t => <li key={t}>{t}</li>)}</ul>
      <div className="mon-grid">
        <figure className="mon-chart" data-testid="gauge-fleet-chart">
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Forecast error against reported k for ${rows.length} models in ${regime}. The dashed vertical line is the true stiffness ${truth}. Points on the line report the right k, lower points forecast better.`}>
            {yt.map(v => <g key={v}><line x1={L} x2={L + pw} y1={Y(v)} y2={Y(v)} className="grid-line" /><text x={L - 6} y={Y(v) + 3} textAnchor="end" className="axis-text">{(10 ** v).toExponential(1)}</text></g>)}
            {xt.map(v => <text key={v} x={X(v)} y={H - 20} textAnchor="middle" className="axis-text">{v.toFixed(2)}</text>)}
            <line x1={X(truth)} x2={X(truth)} y1={T} y2={T + ph} stroke="#f2bc72" strokeDasharray="4 4" />
            <text x={X(truth)} y={T - 4} textAnchor="middle" className="axis-text">true {truth.toFixed(2)}</text>
            {rows.map(r => { const c = METHOD_COLOR[r.variant]; return <circle key={r.id} cx={X(r.reported_k as number)} cy={Y(log10c(r.test_position_rmse_50))} r="4.5" fill={r.setting === "base" ? c : "none"} fillOpacity=".8" stroke={c} strokeWidth="1.6"><title>{`${r.id}: k ${f(r.reported_k as number)}, residual slope ${f(r.residual_slope)}, 50-step RMSE ${r.test_position_rmse_50.toExponential(2)}`}</title></circle>; })}
            <text x={L + pw / 2} y={H - 4} textAnchor="middle" className="axis-text">reported k</text>
            <text transform={`translate(10 ${T + ph / 2}) rotate(-90)`} textAnchor="middle" className="axis-text">50-step forecast RMSE, log</text>
          </svg>
          <figcaption>One point per model, ten data draws each. {methods.map(m => <span key={m} style={{ color: METHOD_COLOR[m] }}>{m} </span>)} Filled: base setting. Open: k rate x10.</figcaption>
        </figure>
        <div className="mon-table-wrap">
          <table className="extras-table mon-table" data-testid="gauge-fleet-table">
            <caption>{regime}, true stiffness at rest {truth.toFixed(2)}{regime === "R3" ? " (spring 1.00 plus the omitted 0.30)" : ""}. Means over ten draws. Error is the geometric mean of the stored test evaluation.</caption>
            <thead><tr><th scope="col">Model</th><th scope="col">Reported k</th><th scope="col">Residual slope</th><th scope="col">Total</th><th scope="col">Wrong k</th><th scope="col">Flagged</th><th scope="col">RMSE 50</th></tr></thead>
            <tbody>{groups.map(g => <tr key={g.setting + g.variant} data-testid={`gauge-row-${g.variant}-${g.setting}`}><th scope="row">{g.variant} {SETTING_LABEL[g.setting]}</th><td>{f(g.mean_reported_k)}</td><td>{f(g.mean_residual_slope)}</td><td>{f(g.mean_k_eff)}</td>
              <td>{g.reported_wrong} of {g.models}</td><td>{g.flagged} of {g.models}</td><td>{g.geomean_test_position_rmse_50.toExponential(2)}</td></tr>)}</tbody>
          </table>
        </div>
      </div>
      <p className="extras-note warn" data-testid="gauge-blind-spot"><TriangleAlert size={14} />{a.blind_spot} For R1 and R2 see the data-weighted index in the Research gauge lab.</p>
      <p className="extras-note">Synthetic data and locally trained models, one optimiser seed per draw. M4 here is not the M4 of the original 60: its penalty is ten times smaller. {a.summary.models} models, each hash-checked against the gauge manifest ({a.manifest_sha256.slice(0, 12)}…). These counts are separate from the original 60.</p>
    </div>
  );
}
