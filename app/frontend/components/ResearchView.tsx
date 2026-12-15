import {ArrowRight,FlaskConical,Info,ShieldCheck,TriangleAlert} from "lucide-react";
import type {ResearchStudy} from "@/lib/api";

const number=(n:number|null|undefined)=>typeof n==="number"&&Number.isFinite(n)?n.toFixed(6):"—";
const short=(value:string|null|undefined)=>value?`${value.slice(0,14)}…${value.slice(-8)}`:"Not available";

export default function ResearchView({studies,selected,busy,error,onSelect,children}:{studies:ResearchStudy[];selected:ResearchStudy|null;busy:boolean;error:string;onSelect:(id:string)=>void;children?:React.ReactNode}){
  return <main className="single-view research-view">
    <div className="view-intro"><span className="eyebrow">RESEARCH / FROZEN STUDIES</span><h1>Evidence, across experiments</h1><p>Every value below comes from a saved analysis artifact. These studies use locally generated synthetic systems; they do not establish performance on physical measurements.</p></div>
    {error&&<div className="research-warning" role="alert"><TriangleAlert size={16}/>{error}</div>}
    {busy&&!studies.length&&<div className="state-card">Loading study records from the research API…</div>}
    {!busy&&!studies.length&&!error&&<div className="state-card">No verified study summaries are available from the API.</div>}
    <div className="study-grid">{studies.map(study=><button key={study.id} className={`study-card ${selected?.id===study.id?"active":""}`} onClick={()=>onSelect(study.id)} aria-label={`Inspect ${study.title}`}>
      <div className="study-card-top"><span className="eyebrow">{study.id.toUpperCase()}</span><ArrowRight size={16}/></div>
      <h2>{study.title}</h2><p>{study.source_label}</p>
      <div className="study-card-stats"><span><strong>{study.independent_draws}</strong> independent draws</span><span><strong>{study.trained_checkpoints}</strong> checkpoints</span><span><strong>{study.evaluation_records}</strong> evaluations</span></div>
      <div className="study-card-result"><span>{study.primary.condition} · {study.primary.metric}</span><div>{Object.entries(study.primary.means).map(([model,value])=><small key={model}><b>{model}</b> {number(value)}</small>)}</div></div>
    </button>)}</div>
    {selected&&<section className="study-detail" aria-label={`${selected.title} evidence`}>
      <div className="study-detail-head"><div><span className="eyebrow">SELECTED STUDY / {selected.id.toUpperCase()}</span><h2>{selected.title}</h2></div><span className="study-source"><FlaskConical size={14}/>{selected.source_label}</span></div>
      <div className="study-summary"><div><span className="eyebrow">PRIMARY COMPARISON</span><strong>{selected.primary.wins?.count ?? "—"} / {selected.primary.wins?.total ?? "—"}</strong><small>{selected.primary.wins?.label ?? "draw-level result"}</small></div><div><span className="eyebrow">PAIRED EXACT P</span><strong>{number(selected.primary.p_value)}</strong><small>Conditional on this synthetic design</small></div><div><span className="eyebrow">EVIDENCE STATUS</span><strong className="study-status"><ShieldCheck size={16}/>{selected.provenance.evidence_status.replaceAll("_"," ")}</strong><small>Recorded status; no request-time verification implied</small></div></div>
      {selected.conditions&&<div className="study-conditions"><h3>Held-out conditions</h3><div className="study-table"><div className="study-table-head"><span>Condition</span><span>Model means · lower is better</span><span>Paired p</span></div>{Object.entries(selected.conditions).map(([condition,data])=><div className="study-table-row" key={condition}><strong>{condition.replaceAll("_"," ")}</strong><div>{Object.entries(data.means).map(([model,value])=><span key={model}><b>{model}</b> {number(value)}</span>)}</div><code>{number(data.p_value)}</code></div>)}</div></div>}
      <div className="study-provenance"><h3><ShieldCheck size={17}/> Provenance</h3><div><span>Protocol SHA-256</span><code title={selected.provenance.protocol_sha256}>{short(selected.provenance.protocol_sha256)}</code></div><div><span>Analysis SHA-256</span><code title={selected.provenance.analysis_sha256}>{short(selected.provenance.analysis_sha256)}</code></div><div><span>Evidence manifest</span><code title={selected.provenance.evidence_manifest_sha256||"Not available"}>{short(selected.provenance.evidence_manifest_sha256)}</code></div></div>
      <div className="study-limitations"><h3><Info size={17}/> Interpretation limits</h3><ul>{selected.limitations.map((limit,i)=><li key={i}>{limit}</li>)}</ul></div>
    </section>}
    {children}
  </main>;
}
