"use client";
import { useEffect, useMemo, useState } from "react";
import { ArrowLeft, ArrowRight, FlaskConical, Info, ShieldCheck } from "lucide-react";
import { getOriginalStudy, getPhase21, type OriginalStudy, type Phase21, type Regime } from "@/lib/api";
import { buildProof, type ProofStep } from "@/lib/proof";
import GaugeStory from "./GaugeStory";

const sci = (x: number) => (x < 1e-3 ? x.toExponential(2) : x.toFixed(4));
const short = (v?: string) => (v ? `${v.slice(0, 12)}…${v.slice(-7)}` : "—");

/** A guided walk through R0 to R3: what the physics is missing, what each model reached, and which frozen-protocol tests cover it. */
export default function ProofMode({ regimes, onOpenLab }: { regimes: Regime[]; onOpenLab: (regime: string) => void }) {
  const [studies, setStudies] = useState<Record<string, OriginalStudy>>({}), [phase, setPhase] = useState<Phase21 | null>(null), [error, setError] = useState(""), [busy, setBusy] = useState(true), [i, setI] = useState(0);
  const ids = useMemo(() => regimes.filter(r => r.physics).map(r => r.id), [regimes]);
  useEffect(() => {
    if (!ids.length) return;
    let live = true; setBusy(true); setError("");
    Promise.all([Promise.all(ids.map(id => getOriginalStudy(id))), getPhase21().catch(() => null)])
      .then(([list, p]) => { if (!live) return; setStudies(Object.fromEntries(list.map(s => [s.regime, s]))); setPhase(p); })
      .catch(e => live && setError(e instanceof Error ? e.message : String(e))).finally(() => live && setBusy(false));
    return () => { live = false; };
  }, [ids]);
  const steps: ProofStep[] = useMemo(() => buildProof(regimes.filter(r => r.physics).map(r => ({ id: r.id, physics: r.physics! })), studies, phase?.primary ?? [], phase?.limitations ?? []), [regimes, studies, phase]);
  const step = steps[Math.min(i, steps.length - 1)];
  const worst = step ? Math.max(...step.observations.map(o => o.rmse50), 1e-12) : 1;
  const floor = step ? Math.max(Math.min(...step.observations.map(o => o.rmse50), worst), 1e-12) : 1e-12;
  const bar = (v: number) => (worst === floor ? 100 : 6 + 94 * (Math.log10(v) - Math.log10(floor)) / (Math.log10(worst) - Math.log10(floor)));
  return (
    <main className="single-view proof-view" data-testid="proof-mode" onKeyDown={e => { const tg = e.target as HTMLElement; if (tg.tagName === "INPUT" || tg.tagName === "SELECT" || tg.tagName === "TEXTAREA" || tg.closest("[role=tablist]")) return; if (e.key === "ArrowRight") setI(x => Math.min(steps.length - 1, x + 1)); if (e.key === "ArrowLeft") setI(x => Math.max(0, x - 1)); }}>
      <div className="view-intro"><span className="eyebrow">GUIDED PROOF / R0 TO R3</span><h1>When does a neural residual help?</h1>
        <p>{steps.length || regimes.length} synthetic regimes, each adding one thing the known spring does not contain. The tables come from stored studies and the bar lengths are computed here from those values. Nothing here is a claim about real hardware.</p></div>
      {error && <div className="research-warning" role="alert">{error}</div>}
      {busy && <div className="state-card">Loading the four regime studies…</div>}
      {!busy && !step && !error && <div className="state-card">No regime studies are available from the API.</div>}
      {step && <>
        <div className="proof-steps" role="tablist" aria-label="Regimes" onKeyDown={e => { const keys: Record<string, number> = { ArrowRight: Math.min(steps.length - 1, i + 1), ArrowLeft: Math.max(0, i - 1), Home: 0, End: steps.length - 1 }; if (e.key in keys) { e.preventDefault(); const k = keys[e.key]; setI(k); requestAnimationFrame(() => document.getElementById(`proof-tab-${steps[k].regime}`)?.focus()); } }}>{steps.map((s, k) => <button key={s.regime} id={`proof-tab-${s.regime}`} role="tab" aria-selected={k === i} aria-controls="proof-panel" tabIndex={k === i ? 0 : -1} className={k === i ? "selected" : ""} onClick={() => setI(k)} data-testid={`proof-tab-${s.regime}`}><b>{s.regime}</b><small>{s.title.split(": ")[1]}</small></button>)}</div>
        <section className="proof-card" id="proof-panel" role="tabpanel" aria-labelledby={`proof-tab-${step.regime}`} data-testid="proof-card">
          <span className="eyebrow">STEP {i + 1} OF {steps.length}</span><h2 aria-live="polite">{step.title}</h2>
          <p className="proof-mismatch" data-testid="proof-mismatch">{step.mismatch}</p>
          <table className="proof-table" data-testid="proof-observations"><caption>Position RMSE after 50 and 200 rollout steps, mean over three seeds. Lower is better. Bars are on a log scale.</caption>
            <thead><tr><th scope="col">model</th><th scope="col">role</th><th scope="col">step 50</th><th scope="col"><span className="sr-only">step 50 bar</span></th><th scope="col">step 200</th><th scope="col">fitted k</th></tr></thead>
            <tbody>{step.observations.map(o => <tr key={o.model} className={o.model === step.best ? "best" : ""}><th scope="row">{o.model}{o.model === step.best ? " (lowest)" : ""}</th><td>{o.role}</td><td>{sci(o.rmse50)}</td><td><i className="proof-bar" style={{ width: `${bar(o.rmse50)}%` }} /></td><td>{sci(o.rmse200)}</td><td>{o.fittedK === null ? "none" : o.fittedK.toFixed(3)}</td></tr>)}</tbody></table>
          <ul className="proof-lessons">{step.lessons.map((l, k) => <li key={k}>{l}</li>)}</ul>
          {step.tests.length > 0 && <div className="proof-tests" data-testid="proof-tests"><h3><FlaskConical size={15} /> Frozen-protocol paired tests, matched 180-iteration budget</h3>
            {step.tests.map((t, k) => <p key={k} className={t.rejected ? "rej" : ""}>{t.text} Holm-adjusted p = {t.pHolm.toFixed(4)}, {t.rejected ? "rejected at 0.05" : "not rejected"}.</p>)}</div>}
          <GaugeStory regime={step.regime} />
          <div className="proof-caveats"><h3><Info size={15} /> Read this with</h3><ul>{step.caveats.map((c, k) => <li key={k}>{c}</li>)}</ul></div>
          <div className="proof-actions"><button onClick={() => setI(Math.max(0, i - 1))} disabled={i === 0}><ArrowLeft size={15} /> Previous</button>
            <button onClick={() => onOpenLab(step.regime)} data-testid="proof-open-lab">Inspect a {step.regime} run in the Lab</button>
            <button onClick={() => setI(Math.min(steps.length - 1, i + 1))} disabled={i === steps.length - 1}>Next <ArrowRight size={15} /></button></div>
        </section>
        {phase && <section className="proof-foot" data-testid="proof-provenance"><h3><ShieldCheck size={15} /> Source</h3>
          <p>{phase.scope}. {phase.primary_rejections} of {phase.primary.length} frozen-protocol tests rejected at 0.05 after Holm correction. Everything else is exploratory.</p>
          <p>Protocol <code title={phase.provenance.protocol_sha256}>{short(phase.provenance.protocol_sha256)}</code> · analysis <code title={phase.provenance.analysis_sha256}>{short(phase.provenance.analysis_sha256)}</code> · {phase.provenance.status.replaceAll("_", " ")}</p></section>}
      </>}
    </main>
  );
}
