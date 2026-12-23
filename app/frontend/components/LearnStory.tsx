"use client";
import { useEffect, useMemo, useState } from "react";
import { ArrowRight, Play, RotateCcw } from "lucide-react";
import { createRun, getOriginalStudy, type OriginalStudy, type Run } from "@/lib/api";
import { manifestName } from "@/lib/gauge_models";
import GaugeStory from "./GaugeStory";

const REGIMES = ["R0", "R1", "R2", "R3"];
const STEPS = ["The experiment", "The prediction", "The parameter", "The evidence"];
const MODEL_ROLE: Record<string, string> = {
  M0: "known physics only (learns k)",
  M1: "neural network only",
  M2: "known physics + unconstrained neural residual",
  M3: "physics + residual with a size penalty",
  M4: "physics + residual with a projection penalty",
};
const f = (n: number | null | undefined, d = 4) => (typeof n === "number" && Number.isFinite(n) ? n.toFixed(d) : "—");

function Bars({ study }: { study: OriginalStudy }) {
  const max = Math.max(...study.models.map(m => m.mean_q_rmse_50)) * 1.12;
  const best = study.models.reduce((a, b) => (b.mean_q_rmse_50 < a.mean_q_rmse_50 ? b : a));
  return (
    <svg className="story-chart" viewBox="0 0 640 220" role="img" aria-label="Mean position RMSE over the first 50 steps for each model">
      {study.models.map((m, i) => {
        const y = 18 + i * 40, w = (m.mean_q_rmse_50 / max) * 430;
        return <g key={m.model}>
          <text x="0" y={y + 16} className="chart-label">{m.model}</text>
          <rect x="44" y={y} width={w} height="24" rx="3" className={m.model === best.model ? "bar best" : "bar"} />
          {m.seeds.map(s => <line key={s.seed} x1={44 + (s.q_rmse_50 / max) * 430} x2={44 + (s.q_rmse_50 / max) * 430} y1={y + 3} y2={y + 21} className="seed-tick" />)}
          <text x={52 + w} y={y + 17} className="chart-value">{f(m.mean_q_rmse_50, 5)}</text>
        </g>;
      })}
      <text x="44" y="214" className="chart-axis">position RMSE, first 50 rollout steps (lower is better). Bars are seed means, ticks are the three seeds.</text>
    </svg>
  );
}

function Dots({ study, reference }: { study: OriginalStudy; reference: { value: number; label: string } }) {
  const ks = study.models.flatMap(m => m.seeds.map(s => s.k_estimate)).filter((k): k is number => k !== null);
  const lo = Math.min(...ks, reference.value) - 0.08, hi = Math.max(...ks, reference.value) + 0.08;
  const x = (k: number) => 110 + ((k - lo) / (hi - lo)) * 500;
  const ticks = Array.from({ length: 5 }, (_, i) => lo + (i * (hi - lo)) / 4);
  return (
    <svg className="story-chart" viewBox="0 0 640 250" role="img" aria-label="Fitted stiffness k for each model and seed against the reference value">
      {ticks.map(t => <g key={t}><line x1={x(t)} x2={x(t)} y1="10" y2="208" className="grid-line" /><text x={x(t)} y="224" textAnchor="middle" className="chart-axis">{t.toFixed(2)}</text></g>)}
      <line x1={x(reference.value)} x2={x(reference.value)} y1="6" y2="208" className="ref-line" />
      <text x={x(reference.value)} y="244" textAnchor="middle" className="chart-ref">{reference.label} {reference.value.toFixed(3)}</text>
      <text x="0" y="244" className="chart-axis">fitted k, one dot per seed</text>
      {study.models.map((m, i) => {
        const y = 28 + i * 38;
        return <g key={m.model}>
          <text x="0" y={y + 4} className="chart-label">{m.model}</text>
          {m.mean_k_estimate === null ? <text x="110" y={y + 4} className="chart-axis">no known-physics stiffness in this model</text>
            : m.seeds.map(s => <circle key={s.seed} cx={x(s.k_estimate as number)} cy={y} r="6" className="dot" />)}
        </g>;
      })}
    </svg>
  );
}

export default function LearnStory({ run, onOpenLab }: { run: Run | null; onOpenLab: () => void }) {
  const [regime, setRegime] = useState("R2");
  const [step, setStep] = useState(0);
  const [study, setStudy] = useState<OriginalStudy | null>(null);
  const [error, setError] = useState("");
  const [live, setLive] = useState<Run[]>([]);
  const [liveBusy, setLiveBusy] = useState(false);

  useEffect(() => {
    let active = true; setStudy(null); setError(""); setLive([]);
    getOriginalStudy(regime).then(d => active && setStudy(d)).catch(e => active && setError(e instanceof Error ? e.message : String(e)));
    return () => { active = false; };
  }, [regime]);

  const facts = useMemo(() => {
    if (!study) return null;
    const g = study.generator;
    const reference = regime === "R2" && g.projected_stiffness ? { value: g.projected_stiffness, label: "projected stiffness" }
      : regime === "R3" ? { value: g.effective_linear_k, label: "effective stiffness" } : { value: g.linear_k, label: "generator k" };
    const best = study.models.reduce((a, b) => (b.mean_q_rmse_50 < a.mean_q_rmse_50 ? b : a));
    const worst = study.models.reduce((a, b) => (b.mean_q_rmse_50 > a.mean_q_rmse_50 ? b : a));
    const withK = study.models.filter(m => m.mean_k_estimate !== null);
    const closest = withK.reduce((a, b) => (Math.abs((b.mean_k_estimate as number) - reference.value) < Math.abs((a.mean_k_estimate as number) - reference.value) ? b : a));
    return { reference, best, worst, closest };
  }, [study, regime]);

  /** The two studies run on different data, so a table never holds models of both. */
  const runLive = async (ids: string[]) => {
    setLiveBusy(true); setError(""); setLive([]);
    try {
      const rows: Run[] = [];
      for (const id of ids) rows.push(await createRun({ regime, model_id: id, split: "test", sample_index: 0, horizon: 50 }));
      setLive(rows);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setLiveBusy(false); }
  };

  const headline = ["A known physical system, with a missing term", "A good forecast is only one measure", "The fitted coefficient can tell another story", "Follow the result back to its source"][step];
  return (
    <main className="single-view story" data-testid="learn-story">
      <div className="view-intro"><span className="eyebrow">GUIDED RESEARCH STORY</span><h1>Prediction is not identification</h1>
        <p>Frozen results from the original synthetic study, with three optimizer seeds per model and 40 held-out trajectories. Pick a regime, then walk through the four steps.</p></div>
      <div className="story-regimes" role="tablist" aria-label="Physical regime">
        {REGIMES.map(r => <button key={r} role="tab" aria-selected={regime === r} className={regime === r ? "selected" : ""} onClick={() => setRegime(r)}>{r}</button>)}
      </div>
      <div className="proof-layout">
        <div className="proof-menu">{STEPS.map((x, i) => <button key={x} className={step === i ? "active" : ""} onClick={() => setStep(i)}><span>0{i + 1}</span>{x}<ArrowRight size={15} /></button>)}</div>
        <div className="proof-body">
          <span className="eyebrow">STEP 0{step + 1} · {regime}</span><h2>{headline}</h2>
          {error && <div className="error-banner" role="alert"><span>{error}</span></div>}
          {!study || !facts ? <p>{error ? "" : "Loading frozen results…"}</p> : <>
            {step === 0 && <>
              <p>A six-node chain of masses joined by springs. The known law is linear with stiffness k. {study.interpretation}</p>
              <ul className="story-list">{study.models.map(m => <li key={m.model}><strong>{m.model}</strong> {MODEL_ROLE[m.model]}</li>)}<li data-testid="story-m5"><strong>M5</strong> physics + residual with its slope at rest removed (gauge-fixed). It comes from a later study, see step 03.</li></ul>
              <p className="story-note">Generator: linear k = {f(study.generator.linear_k, 2)}, damping c = {f(study.generator.damping_c, 2)}, cubic β = {f(study.generator.cubic_beta, 2)}, extra linear Δk = {f(study.generator.delta_k, 2)}.</p>
            </>}
            {step === 1 && <>
              <Bars study={study} />
              <p>Lowest forecast error: <strong>{facts.best.model}</strong> ({f(facts.best.mean_q_rmse_50, 5)}). Highest: <strong>{facts.worst.model}</strong> ({f(facts.worst.mean_q_rmse_50, 5)}), about {(facts.worst.mean_q_rmse_50 / facts.best.mean_q_rmse_50).toFixed(1)} times larger.</p>
            </>}
            {step === 2 && <>
              <Dots study={study} reference={facts.reference} />
              <p>{facts.best.mean_k_estimate === null
                ? `${facts.best.model} forecasts best but has no known-physics stiffness to compare.`
                : `${facts.best.model} forecasts best, with a fitted k of ${f(facts.best.mean_k_estimate, 3)}, which is ${f(Math.abs((facts.best.mean_k_estimate as number) - facts.reference.value), 3)} from the ${facts.reference.label} ${f(facts.reference.value, 3)}.`}{" "}
                {facts.closest.model === facts.best.model ? "Here the best forecaster also has the k closest to the reference." : `The model whose k is closest to the reference is ${facts.closest.model}, and it is not the best forecaster.`}</p>
              <p className="story-note">{regime === "R2" ? "In R2 the cubic term means there is no single correct linear k, so compare with the projected stiffness, not 1.0. A flexible residual can also absorb part of the linear force, which shifts k without changing the forecast." : regime === "R3" ? "In R3 two different splits between known and learned terms produce identical trajectories, so k cannot be identified from forecasts at all." : "Closeness to the reference is a diagnostic, not proof of identification."}</p>
              <GaugeStory regime={regime} />
            </>}
            {step === 3 && <>
              <div className="proof-fact"><span>FROZEN EVIDENCE</span><strong>evaluation.json {study.provenance.evaluation_sha256.slice(0, 16)}…</strong><small>{study.provenance.status.replaceAll("_", " ")} · {study.scope}</small></div>
              <p>Every number above comes from that file, whose hash must equal the frozen run manifest or the API refuses to serve it. To see the pipeline behind one cell, run live and verified models on one trajectory.</p>
              <button className="proof-next" onClick={() => runLive(["M0", "M2", "M4"].map(m => `${regime}-${m}-s11`))} disabled={liveBusy} data-testid="story-live-run">{liveBusy ? <><RotateCcw size={15} className="spin" /> Running three models…</> : <><Play size={15} /> Run {regime} M0, M2, M4 live</>}</button>
              <button className="proof-next" onClick={() => runLive(["M2-d301000", "M5-d301000", "M5-d301000-k10"].map(m => `${regime}-${m}`))} disabled={liveBusy} data-testid="story-live-gauge"><Play size={15} /> Run {regime} M2 and M5 live, gauge study</button>
              {live.length > 0 && <table className="story-table" data-testid="story-live-table"><thead><tr><th>model</th><th>position RMSE</th><th>fitted k</th><th>checkpoint</th><th>run</th></tr></thead>
                <tbody>{live.map(r => <tr key={r.run_id}><td>{r.model_id}</td><td>{f(r.metrics.position_rmse, 6)}</td><td>{f(r.metrics.fitted_k, 4)}</td>
                  <td>{r.verification?.checkpoint_matches_frozen_manifest ? `matches ${manifestName(r)}` : "not verified"}</td><td><code>{r.run_id.slice(0, 10)}…</code></td></tr>)}</tbody></table>}
              {live.length > 0 && <p className="story-note">One trajectory and one seed per model: an illustration of the pipeline. The stored tables in steps 02 and 03 are the evidence.</p>}
              {run && <p className="story-note">Your Lab run: {run.model_id}, position RMSE {f(run.metrics.position_rmse, 6)}.</p>}
              <button className="proof-next" onClick={onOpenLab}>Open the Lab <ArrowRight size={15} /></button>
            </>}
          </>}
          <button className="proof-next" onClick={() => setStep((step + 1) % 4)}>{step === 3 ? "Start again" : "Next insight"}<ArrowRight size={17} /></button>
        </div>
      </div>
    </main>
  );
}
