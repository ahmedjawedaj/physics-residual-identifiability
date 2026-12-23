"use client";
import { useEffect, useState } from "react";
import { Info, TriangleAlert } from "lucide-react";
import { getGaugeAudit, getPhase22, type GaugeAudit, type Phase22 } from "@/lib/api";
import { SETTING_LABEL, gaugeFindings, gaugeTests } from "@/lib/gauge_models";

const sci = (x: number) => (x < 1e-3 ? x.toExponential(2) : x.toFixed(4));

/** The M5 chapter for Proof and Learn. It has its own table, because the gauge study is a different study from the original 60. */
export default function GaugeStory({ regime }: { regime: string }) {
  const [a, setA] = useState<GaugeAudit | null>(null), [p, setP] = useState<Phase22 | null>(null), [err, setErr] = useState("");
  useEffect(() => {
    let live = true;
    Promise.all([getGaugeAudit(), getPhase22()]).then(([x, y]) => { if (live) { setA(x); setP(y); } }).catch(e => live && setErr(e instanceof Error ? e.message : String(e)));
    return () => { live = false; };
  }, []);
  if (err) return <div className="lane-note bad" role="alert" data-testid="gauge-story-error"><TriangleAlert size={14} /><span>The gauge study could not be loaded. {err}</span></div>;
  if (!a || !p) return <p className="story-note">Loading the gauge study.</p>;
  const rows = a.groups.filter(g => g.regime === regime), tests = gaugeTests(p, regime);
  return (
    <section className="gauge-story" data-testid="gauge-story" aria-label={`M5 in ${regime}`}>
      <h3><Info size={15} /> The gauge fix, M5, in {regime}</h3>
      <p className="story-note">M5 is M2 with the displacement slope of its residual removed at rest, so k has to carry all of the stiffness there. {a.note} Do not compare this table with the one above.</p>
      <div className="extras-table-wrap"><table className="extras-table" data-testid="gauge-story-table"><caption>Means over ten data draws, one optimiser seed. True stiffness at rest {rows[0].tangent_stiffness.toFixed(2)}. Error is position RMSE at step 50.</caption>
        <thead><tr><th scope="col">model</th><th scope="col">reported k</th><th scope="col">hidden in residual</th><th scope="col">error</th></tr></thead>
        <tbody>{rows.map(g => <tr key={g.variant + g.setting} className={g.variant === "M5" ? "rej" : ""}><th scope="row">{g.variant} {SETTING_LABEL[g.setting]}</th><td>{g.mean_reported_k.toFixed(3)}</td><td>{(Math.abs(g.mean_residual_slope) < 5e-4 ? 0 : g.mean_residual_slope).toFixed(3)}</td><td>{sci(g.geomean_test_position_rmse_50)}</td></tr>)}</tbody></table></div>
      <ul className="story-list" data-testid="gauge-story-findings">{gaugeFindings(a.groups, regime, a.fresh_seed_error_ratio).map(t => <li key={t}>{t}</li>)}</ul>
      {tests.length > 0 ? <div className="proof-tests" data-testid="gauge-story-tests"><h3>Frozen-protocol tests of M5, base setting</h3>{tests.map(t => <p key={t.text} className={t.rejected ? "rej" : ""}>{t.text}</p>)}</div>
        : <p className="story-note">No frozen-protocol test covers M5 in this regime. Read the table as descriptive.</p>}
    </section>
  );
}
