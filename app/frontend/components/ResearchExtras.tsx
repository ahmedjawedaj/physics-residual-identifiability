"use client";
import { useEffect, useState } from "react";
import { Database, FlaskConical, ShieldCheck, TriangleAlert } from "lucide-react";
import { getD1, getOfficial, getPhase21, getTaValidation, type D1Summary, type OfficialSummary, type Phase21, type TaValidation } from "@/lib/api";
import { d1View, phase21Check, stuttgartRows, taValidationView, taScaledView, type TaPenaltyRow } from "@/lib/research_extras";
import GaugeLab from "./GaugeLab";

const num = (x: number | undefined, d = 4) => (typeof x === "number" && Number.isFinite(x) ? (x !== 0 && Math.abs(x) < 1e-3 ? x.toExponential(2) : x.toFixed(d)) : "—");
const short = (v?: string) => (v ? `${v.slice(0, 12)}…${v.slice(-7)}` : "—");

/** Phase 21, the official external benchmarks and the D1 coverage dataset, each straight from its stored summary. */
export default function ResearchExtras() {
  const [p, setP] = useState<Phase21 | null>(null), [o, setO] = useState<OfficialSummary | null>(null), [d, setD] = useState<D1Summary | null>(null), [ta, setTa] = useState<TaValidation | null>(null), [err, setErr] = useState<string[]>([]);
  useEffect(() => {
    let live = true; const bad: string[] = [];
    Promise.all([getPhase21().then(setP).catch(e => bad.push(`Phase 21: ${e.message}`)), getOfficial().then(setO).catch(e => bad.push(`Official benchmarks: ${e.message}`)), getD1().then(setD).catch(e => bad.push(`D1 dataset: ${e.message}`)), getTaValidation().then(setTa).catch(e => bad.push(`Validation-selected penalty: ${e.message}`))]).then(() => live && setErr(bad));
    return () => { live = false; };
  }, []);
  const chk = p ? phase21Check(p) : null, dv = d ? d1View(d) : null, tv = ta ? taValidationView(ta) : null;
  return (
    <div className="research-extras" data-testid="research-extras">
      {err.map(e => <div key={e} className="research-warning" role="alert"><TriangleAlert size={16} />{e}</div>)}
      {p && chk && <section className="study-detail" aria-label="Phase 21 matched budget study" data-testid="phase21">
        <div className="study-detail-head"><div><span className="eyebrow">MATCHED-BUDGET STUDY / {p.id}</span><h2>Ten data draws, one budget</h2></div><span className="study-source"><FlaskConical size={14} />{p.scope}</span></div>
        <p className="extras-lead" data-testid="phase21-count">{chk.rejected} of {chk.rows} frozen-protocol tests rejected at 0.05 after Holm correction{chk.consistent ? "" : " (stored total disagrees, check the analysis)"}. {p.sensitivity_rejections} rejections in the sensitivity run. {p.failed_jobs} failed jobs.</p>
        <div className="extras-table-wrap"><table className="extras-table"><caption>First minus second, mean over ten draws. A positive difference means the second model is lower.</caption>
          <thead><tr><th scope="col">regime</th><th scope="col">metric</th><th scope="col">pair</th><th scope="col">mean diff</th><th scope="col">first lower</th><th scope="col">p raw</th><th scope="col">p Holm</th><th scope="col">result</th></tr></thead>
          <tbody>{p.primary.map((r, i) => <tr key={i} className={r["reject_at_0.05"] ? "rej" : ""}><td>{r.regime}</td><td>{r.metric === "position_rmse_step50_test" ? "RMSE step 50" : "|k − 1|"}</td><td>{r.first} − {r.second}</td><td>{num(r.mean_difference)}</td><td>{r.first_lower_in_draws} / {r.of_draws}</td><td>{num(r.p_raw, 4)}</td><td>{num(r.p_holm, 4)}</td><td>{r["reject_at_0.05"] ? "rejected" : "not rejected"}</td></tr>)}</tbody></table></div>
        <div className="study-limitations"><h3>Limits</h3><ul>{p.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul></div>
        <div className="study-provenance"><h3><ShieldCheck size={17} /> Provenance</h3><div><span>Protocol SHA-256</span><code title={p.provenance.protocol_sha256}>{short(p.provenance.protocol_sha256)}</code></div><div><span>Analysis SHA-256</span><code title={p.provenance.analysis_sha256}>{short(p.provenance.analysis_sha256)}</code></div><div><span>Status</span><code>{p.provenance.status.replaceAll("_", " ")}</code></div></div>
      </section>}
      <GaugeLab />
      {ta && tv && <section className="study-detail" aria-label="Penalty chosen on validation loss" data-testid="ta-validation">
        <div className="study-detail-head"><div><span className="eyebrow">EXPLORATORY STUDY / {ta.id}</span><h2>Does validation loss pick the penalty that recovers stiffness?</h2></div><span className="study-source"><FlaskConical size={14} />{ta.scope}</span></div>
        <p className="extras-lead" data-testid="ta-validation-lead">In {tv.noPenaltyRegimes.length ? tv.noPenaltyRegimes.join(" and ") : "no regime"} validation chose no penalty (plain M2) in all {tv.seeds} seeds, so the stiffness error stayed above {ta.wrong_threshold}{tv.recoveredRegimes.length ? `. In ${tv.recoveredRegimes.join(" and ")} it chose a large penalty and recovered the stiffness` : ""}.{tv.consistent ? "" : " (the stored pieces disagree, check the analysis)"}</p>
        <div className="extras-table-wrap"><table className="extras-table"><caption>Penalty chosen by validation loss only, per regime and seed. Stiffness error is |fitted k − tangent stiffness|, mean over seeds. Physics counts as right at {ta.wrong_threshold} or below.</caption>
          <thead><tr><th scope="col">regime</th><th scope="col">chosen on validation</th><th scope="col">stiffness error</th><th scope="col">physics right</th><th scope="col">beats physics-only M0</th></tr></thead>
          <tbody>{tv.rows.map(r => <tr key={r.regime} className={r.physicsRight ? "" : "rej"}><th scope="row">{r.regime}</th><td>{r.chosen}</td><td>{num(r.stiffnessError, 3)}</td><td>{r.physicsRight ? "yes" : "no"}</td><td>{r.beatsPhysicsOnly}</td></tr>)}</tbody></table></div>
        {ta.scaled && (() => { const sv = taScaledView(ta.scaled); return <div data-testid="ta-scaled">
          <h3>Scale check ({ta.scaled.id}, R1 and R2 only)</h3>
          <p className="extras-lead" data-testid="ta-scaled-lead">Same {sv.seeds} seeds, repeated with a larger setup than the default study: {sv.setup}. It asks whether the default-size result came from a small or undertrained model.</p>
          <div className="extras-table-wrap"><table className="extras-table"><caption>Penalty chosen by validation loss only. Stiffness error is the mean over seeds. Wrong means above {ta.wrong_threshold}.</caption>
            <thead><tr><th scope="col">regime</th><th scope="col">chosen on validation</th><th scope="col">stiffness error</th><th scope="col">seeds with wrong stiffness</th><th scope="col">beats physics-only M0</th></tr></thead>
            <tbody>{sv.rows.map(r => <tr key={r.regime}><th scope="row">{r.regime}</th><td>{r.chosen}</td><td>{num(r.stiffnessError, 3)}</td><td>{r.wrongPicked}</td><td>{r.beatsPhysicsOnly}</td></tr>)}</tbody></table></div></div>; })()}
        <details className="extras-details"><summary>Every penalty, mean over {tv.seeds} seeds</summary>
          <div className="extras-table-wrap"><table className="extras-table"><caption>Forecast error is the geometric mean position RMSE at step 50 on the test split.</caption>
            <thead><tr><th scope="col">regime</th><th scope="col">penalty</th><th scope="col">validation MSE</th><th scope="col">stiffness error</th><th scope="col">forecast error</th></tr></thead>
            <tbody>{tv.penalties.map((r: TaPenaltyRow, i: number) => <tr key={i}><th scope="row">{r.regime}</th><td>{r.penalty}</td><td>{num(r.validation)}</td><td>{num(r.stiffnessError, 3)}</td><td>{num(r.forecast)}</td></tr>)}</tbody></table></div></details>
        <div className="study-limitations"><h3>Limits</h3><ul>{ta.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul></div>
        <div className="study-provenance"><h3><ShieldCheck size={17} /> Provenance</h3><div><span>Protocol SHA-256</span><code title={ta.provenance.protocol_sha256}>{short(ta.provenance.protocol_sha256)}</code></div><div><span>Analysis SHA-256</span><code title={ta.provenance.analysis_sha256}>{short(ta.provenance.analysis_sha256)}</code></div></div>
      </section>}
      {o && <section className="study-detail" aria-label="Official external benchmarks" data-testid="official">
        <div className="study-detail-head"><div><span className="eyebrow">EXTERNAL BENCHMARKS</span><h2>Published benchmark data and official code</h2></div></div>
        <h3>Stuttgart DaRUS-4768</h3><p className="extras-lead">{o.stuttgart.source}</p>
        <div className="extras-table-wrap"><table className="extras-table"><caption>Test error by model. Lower is better.</caption><thead><tr><th scope="col">model</th><th scope="col">in-distribution</th><th scope="col">rank</th><th scope="col">OOD macro mean</th><th scope="col">rank</th></tr></thead>
          <tbody>{stuttgartRows(o.stuttgart).map(r => <tr key={r.model}><th scope="row">{r.model}</th><td>{num(r.id)}</td><td>{r.idRank}</td><td>{num(r.ood)}</td><td>{r.oodRank}</td></tr>)}</tbody></table></div>
        <p className="extras-note">{o.stuttgart.claim_limits}</p><p className="extras-note warn"><TriangleAlert size={14} /> {o.stuttgart.review_status}</p>
        <h3>NRI spring system, official code</h3><p className="extras-note warn"><TriangleAlert size={14} /> {o.nri.caveat}</p>
        <div className="extras-table-wrap"><table className="extras-table"><caption>Mean over seeds with the spread across seeds.</caption><thead><tr><th scope="col">variant</th><th scope="col">test position RMSE</th><th scope="col">test velocity RMSE</th><th scope="col">fitted k</th></tr></thead>
          <tbody>{Object.entries(o.nri.variants).map(([m, v]) => <tr key={m}><th scope="row">{m}</th><td>{num(v.test_pos_rmse?.mean)} ± {num(v.test_pos_rmse?.sd_over_seeds)}</td><td>{num(v.test_vel_rmse?.mean)} ± {num(v.test_vel_rmse?.sd_over_seeds)}</td><td>{v.fitted_k ? `${num(v.fitted_k.mean)} ± ${num(v.fitted_k.sd_over_seeds)}` : "none"}</td></tr>)}</tbody></table></div>
      </section>}
      {d && dv && <section className="study-detail" aria-label="D1 coverage dataset" data-testid="d1">
        <div className="study-detail-head"><div><span className="eyebrow">DATASET D1</span><h2><Database size={18} /> Coverage dataset, leakage checks</h2></div><span className={`spine-verdict ${dv.passed ? "ok" : "fail"}`} role="status">{dv.passed ? "all checks pass" : "a check failed"}</span></div>
        <p className="extras-lead">{dv.total.toLocaleString()} of {dv.expected.toLocaleString()} expected trajectories. {dv.duplicates} duplicate ids. {dv.overlap} initial states shared across splits.</p>
        <div className="d1-splits">{dv.splits.map(([k, n]) => <span key={k}><b>{n.toLocaleString()}</b> {k.replaceAll("_", " ")}</span>)}</div>
        <ul className="extras-flags">{dv.flags.map(([t, ok]) => <li key={t} className={ok ? "ok" : "bad"}>{ok ? "pass" : "FAIL"}: {t}</li>)}</ul>
        <p className="extras-note">{String((d as any).note ?? "")}</p>
      </section>}
    </div>
  );
}
