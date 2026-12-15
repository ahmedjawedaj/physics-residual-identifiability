"use client";
import { useEffect, useMemo, useState } from "react";
import { ShieldCheck, TriangleAlert } from "lucide-react";
import { getPhase22, getPhase22Lab, type P22Lab, type Phase22 } from "@/lib/api";
import { K_INITS, METHODS, cellSeries, doseRows, initDependence, knockoutCurve, linY, logY, testRows, verdictFor } from "@/lib/gauge_lab";

const COLOR: Record<string, string> = { M2: "#ef8f8d", M4: "#eab778", M5: "#62dedc" };
const short = (v?: string) => (v ? `${v.slice(0, 12)}…${v.slice(-7)}` : "—");
const fmt = (x: number | null | undefined, d = 3) => (typeof x === "number" && Number.isFinite(x) ? (x !== 0 && Math.abs(x) < 1e-3 ? x.toExponential(2) : x.toFixed(d)) : "—");

/** Gauge lab: fitted k against its starting value, and the residual knockout, straight from the stored Phase 22 results. */
export default function GaugeLab() {
  const [p, setP] = useState<Phase22 | null>(null), [err, setErr] = useState("");
  const [setting, setSetting] = useState<"base" | "tuned">("base"), [regime, setRegime] = useState<"R1" | "R2">("R2");
  const [method, setMethod] = useState("M2"), [kInit, setKInit] = useState(0.3), [scaleIdx, setScaleIdx] = useState(2);
  const [lab, setLab] = useState<P22Lab | null>(null), [labErr, setLabErr] = useState("");
  useEffect(() => { let live = true; getPhase22().then(v => live && setP(v)).catch(e => live && setErr(e.message)); return () => { live = false; }; }, []);
  useEffect(() => { if (!METHODS[setting].includes(method)) setMethod("M2"); }, [setting, method]);
  useEffect(() => {
    let live = true; setLabErr("");
    getPhase22Lab({ setting, regime, method: METHODS[setting].includes(method) ? method : "M2", k_init: kInit }).then(v => live && setLab(v)).catch(e => live && setLabErr(e.message));
    return () => { live = false; };
  }, [setting, regime, method, kInit]);
  const curve = useMemo(() => (lab ? knockoutCurve(lab) : []), [lab]);
  if (err) return <div className="research-warning" role="alert"><TriangleAlert size={16} />Phase 22: {err}</div>;
  if (!p) return <div className="extras-note" data-testid="gauge-loading">Loading the gauge study.</div>;
  const W = 520, H = 220, L = 46, B = 28, pw = W - L - 12, ph = H - B - 14;
  const xs = (k: number) => L + ((k - 0.3) / 1.2) * pw;
  const kyScale = (v: number) => 14 + linY(v, 0.2, 1.6, ph);
  const ms = METHODS[setting];
  const dep = Object.fromEntries(ms.map(m => [m, initDependence(p.lab_means, setting, regime, m)]));
  const cur = curve[scaleIdx];
  const KH = 180, ky0 = 10, kx = (i: number) => L + (i / 3) * pw;
  const lo = Math.min(...curve.map(c => c.rmse), 1e-5) * 0.8, hi = Math.max(...curve.map(c => c.rmse), 1e-3) * 1.2;
  return (
    <section className="study-detail" aria-label="Phase 22 gauge lab" data-testid="gauge-lab">
      <div className="study-detail-head"><div><span className="eyebrow">GAUGE LAB / {p.id}</span><h2>Does the fitted k mean anything?</h2></div><span className="study-source"><TriangleAlert size={14} />{p.scope}</span></div>
      <p className="extras-lead">A spring plus neural residual model can move stiffness between its known spring constant k and its residual. The forecast does not change, so fitted k can simply follow the value it started from, and the data fix only k plus the residual slope. Pick a starting k and see where the fit ends.</p>
      <div className="gauge-controls" role="group" aria-label="Gauge lab controls">
        <label>Optimiser <select data-testid="gauge-setting" value={setting} onChange={e => setSetting(e.target.value as "base" | "tuned")}><option value="base">base (confirmatory runs)</option><option value="tuned">k learning rate x10 (exploratory)</option></select></label>
        <label>Regime <select data-testid="gauge-regime" value={regime} onChange={e => setRegime(e.target.value as "R1" | "R2")}><option value="R1">R1 damping omitted</option><option value="R2">R2 cubic term</option></select></label>
        <label>Method <select data-testid="gauge-method" value={method} onChange={e => setMethod(e.target.value)}>{ms.map(m => <option key={m} value={m}>{m}</option>)}</select></label>
        <fieldset className="gauge-kinit"><legend>Starting k</legend>{K_INITS.map(k => <button key={k} type="button" aria-pressed={k === kInit} data-testid={`gauge-kinit-${k}`} className={k === kInit ? "on" : ""} onClick={() => setKInit(k)}>{k}</button>)}</fieldset>
      </div>
      <div className="gauge-grid">
        <figure className="gauge-chart" data-testid="gauge-k-chart">
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Fitted k against starting k for each method. The dotted line is fitted k equal to starting k, the solid line is the generator value 1.0.">
            <line x1={L} x2={L + pw} y1={kyScale(1)} y2={kyScale(1)} stroke="#8a9a9f" strokeWidth="1" />
            <line x1={xs(0.3)} y1={kyScale(0.3)} x2={xs(1.5)} y2={kyScale(1.5)} stroke="#8a9a9f" strokeWidth="1" strokeDasharray="3 3" />
            {K_INITS.map(k => <g key={k}><line x1={xs(k)} x2={xs(k)} y1={14} y2={14 + ph} stroke="rgba(255,255,255,.06)" /><text x={xs(k)} y={H - 10} fontSize="10" textAnchor="middle" fill="#8a9a9f">{k}</text></g>)}
            {[0.4, 0.7, 1.0, 1.3, 1.6].map(v => <text key={v} x={L - 6} y={kyScale(v) + 3} fontSize="10" textAnchor="end" fill="#8a9a9f">{v}</text>)}
            {ms.map(m => { const s = cellSeries(p.lab_means, setting, regime, m); return <g key={m}><polyline fill="none" stroke={COLOR[m]} strokeWidth="2" points={s.map(c => `${xs(c.k_init)},${kyScale(c.fitted_k)}`).join(" ")} />{s.map(c => <circle key={c.k_init} cx={xs(c.k_init)} cy={kyScale(c.fitted_k)} r={c.k_init === kInit && m === method ? 5 : 3} fill={COLOR[m]} />)}</g>; })}
            <text x={L + pw} y={kyScale(1) - 4} fontSize="10" textAnchor="end" fill="#8a9a9f">generator k = 1.0</text>
          </svg>
          <figcaption>Mean fitted k over ten data draws. Dotted line: fitted k equals starting k. {ms.map(m => <span key={m} style={{ color: COLOR[m] }} data-testid={`gauge-dep-${m}`}>{m} slope {fmt(dep[m], 2)} ({verdictFor(dep[m])}). </span>)}</figcaption>
        </figure>
        <div className="gauge-panel" data-testid="gauge-cell">
          <h3>Selected cell: {method}, {regime}, start {kInit}</h3>
          {labErr ? <div className="research-warning" role="alert"><TriangleAlert size={16} />{labErr}</div> : !lab ? <div className="extras-note">Loading.</div> : <>
            <dl className="gauge-stats">
              <div><dt>fitted k</dt><dd data-testid="gauge-fitted-k">{fmt(lab.means.fitted_k, 4)}</dd></div>
              <div><dt>residual linear slope</dt><dd data-testid="gauge-slope">{fmt(lab.means.residual_slope, 4)}</dd></div>
              <div><dt>k + slope (identified)</dt><dd data-testid="gauge-keff">{fmt(lab.means.k_eff, 4)}</dd></div>
              <div><dt>hidden stiffness index (origin)</dt><dd data-testid="gauge-hpi">{fmt(lab.means.hidden_stiffness_index, 3)}</dd></div>
              <div><dt>hidden stiffness index (data weighted)</dt><dd data-testid="gauge-hpi-data">{fmt(lab.means.data_weighted_hidden_stiffness_index, 3)}</dd></div>
              <div><dt>residual force share</dt><dd>{fmt(lab.means.residual_force_share, 3)}</dd></div>
              <div><dt>position RMSE, step 50</dt><dd>{fmt(lab.means.rmse50, 4)}</dd></div>
            </dl>
            <p className="extras-note">The identified quantity is k plus the residual slope. It stays close to the generator value for hybrids even when fitted k does not. The origin index is the residual slope at d = 0 over that total. It is blind to stiffness the residual carries away from the origin, so for M5 it reads about 0 by construction. The data-weighted index projects the residual onto the displacements in the test data and is the one to trust for M5.</p>
          </>}
        </div>
      </div>
      {lab && cur && <div className="gauge-grid">
        <figure className="gauge-chart" data-testid="gauge-knockout">
          <svg viewBox={`0 0 ${W} ${KH + 36}`} role="img" aria-label="Position RMSE at step 50 as the residual is scaled from 0 to 1.5 times.">
            <polyline fill="none" stroke={COLOR[method] ?? "#62dedc"} strokeWidth="2" points={curve.map((c, i) => `${kx(i)},${ky0 + logY(c.rmse, lo, hi, KH)}`).join(" ")} />
            {curve.map((c, i) => <g key={i}><circle cx={kx(i)} cy={ky0 + logY(c.rmse, lo, hi, KH)} r={i === scaleIdx ? 6 : 3.5} fill={i === scaleIdx ? "#fff" : COLOR[method] ?? "#62dedc"} /><text x={kx(i)} y={KH + 30} fontSize="10" textAnchor="middle" fill="#8a9a9f">x{c.scale}</text></g>)}
          </svg>
          <figcaption>Residual knockout, geometric mean over ten draws, log scale. Computed from stored checkpoints at four scales.</figcaption>
        </figure>
        <div className="gauge-panel">
          <label className="gauge-dial">Residual scale <input type="range" min={0} max={curve.length - 1} step={1} value={scaleIdx} data-testid="gauge-dial" aria-valuetext={`residual scaled by ${cur.scale}`} onChange={e => setScaleIdx(Number(e.target.value))} /><b data-testid="gauge-dial-scale">x{cur.scale}</b></label>
          <dl className="gauge-stats"><div><dt>position RMSE at this scale</dt><dd data-testid="gauge-dial-rmse">{fmt(cur.rmse, 4)}</dd></div><div><dt>times the unscaled error</dt><dd data-testid="gauge-dial-factor">{cur.factor >= 10 ? cur.factor.toFixed(0) : cur.factor.toFixed(2)}</dd></div></dl>
          <p className="extras-note">At x0 the residual is removed and the model keeps only its known spring. The size of that jump shows how much of the forecast the residual carries.</p>
        </div>
      </div>}
      <div className="extras-table-wrap"><table className="extras-table" data-testid="gauge-fb"><caption>Confirmatory: slope of fitted k on starting k, and gauge fixing. Exact sign-flip over 10 draws, Holm inside each family.</caption>
        <thead><tr><th scope="col">test</th><th scope="col">mean diff or slope</th><th scope="col">first lower</th><th scope="col">p Holm</th><th scope="col">result</th></tr></thead>
        <tbody>{[...testRows(p.confirmatory.FB_init_dependence, false), ...testRows(p.confirmatory.FE_gauge_fix, false)].map((r, i) => <tr key={i}><th scope="row">{r.label}</th><td>{r.diff}</td><td>{r.lower}</td><td>{r.holm}</td><td>{r.result}</td></tr>)}</tbody></table></div>
      <div className="extras-table-wrap"><table className="extras-table" data-testid="gauge-dose"><caption>Exploratory dose response: slope of fitted k on starting k against the k learning rate multiplier, mean over ten draws, region {regime}. Near 1 means fitted k is the starting value, near 0 means it does not depend on it. A fast k also moves M2.</caption>
        <thead><tr><th scope="col">k learning rate multiplier</th><th scope="col">M2 slope</th><th scope="col">M5 slope</th></tr></thead>
        <tbody>{doseRows(p.exploratory.L_dose_response, regime).map(r => <tr key={r.mult}><th scope="row">x{r.mult}</th><td>{fmt(r.m2, 3)}</td><td>{fmt(r.m5, 3)}</td></tr>)}</tbody></table></div>
      <details className="extras-details"><summary>Exploratory tests: tuned optimiser, seed stability, R0 and R3 controls, fresh seeds (48 rows)</summary>
      <div className="extras-table-wrap"><table className="extras-table" data-testid="gauge-exploratory"><caption>Exploratory (added after earlier results were seen, no confirmatory claim). M5 minus M2 is a log RMSE difference, negative means M5 is lower. Fresh-seed rows pool five new optimiser seeds per draw.</caption>
        <thead><tr><th scope="col">test</th><th scope="col">mean diff or slope</th><th scope="col">first lower</th><th scope="col">p Holm</th><th scope="col">result</th></tr></thead>
        <tbody>{[...testRows(p.exploratory.K_slopes_and_forecast, true), ...testRows(p.exploratory.S_seed_stability, true), ...testRows(p.exploratory.Z_controls_R0_R3, true), ...testRows(p.exploratory.F_fresh_seeds, true)].map((r, i) => <tr key={i}><th scope="row">{r.label}</th><td>{r.diff}</td><td>{r.lower}</td><td>{r.holm}</td><td>{r.result === "rejected" ? "p Holm below 0.05" : "not below 0.05"}</td></tr>)}</tbody></table></div></details>
      <p className="extras-note warn"><TriangleAlert size={14} />{p.exploratory.status}</p>
      <div className="study-limitations"><h3>Limits</h3><ul>{p.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul></div>
      <div className="study-limitations"><h3>Reproduce</h3><pre className="gauge-code">{`cd physics-residual-identifiability
python -m e2lab.phase22_gauge status --root .
python -m e2lab.phase22_analysis --root .
python -m e2lab.phase22_ext_analysis --root .
python scripts/build_gauge_lab.py .`}</pre></div>
      <div className="study-provenance"><h3><ShieldCheck size={17} /> Provenance</h3>
        <div><span>Protocol SHA-256</span><code title={p.provenance.protocol_sha256}>{short(p.provenance.protocol_sha256)}</code></div>
        <div><span>Analysis SHA-256</span><code title={p.provenance.analysis_sha256}>{short(p.provenance.analysis_sha256)}</code></div>
        <div><span>Extension analysis SHA-256</span><code title={p.provenance.analysis_ext_sha256}>{short(p.provenance.analysis_ext_sha256)}</code></div>
        <div><span>Gauge lab table SHA-256</span><code title={p.provenance.gauge_lab_sha256}>{short(p.provenance.gauge_lab_sha256)}</code></div>
        <div><span>Status</span><code>{p.provenance.status.replaceAll("_", " ")}</code></div></div>
    </section>
  );
}
