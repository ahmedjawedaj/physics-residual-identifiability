"use client";
import { useEffect, useMemo } from "react";
import { Activity, ChevronLeft, ChevronRight, Download, Layers3, Pause, Play, ShieldCheck, TriangleAlert } from "lucide-react";
import type { Model, Run } from "@/lib/api";
import { bundleUrl } from "@/lib/api";
import { SETTING_LABEL, laneOf, manifestName } from "@/lib/gauge_models";
import { column, edgesToCsv, errorField, nodeCount, peak, rmseAll, rmsPerFrame, toCsv, totalForce } from "@/lib/series";
import Scene from "./Scene";
import SyncChart from "./SyncChart";
import ErrorHeatmap from "./ErrorHeatmap";
import { ArtifactsPanel, NodeReadout, ReproducePanel } from "./EvidencePanels";
import ForceRibbon from "./ForceRibbon";
import ProvenanceSpine from "./ProvenanceSpine";

export type BoardTab = "Raw outputs" | "Provenance" | "Evidence" | "Model identity" | "Recorded events" | "Reproduce";
export const boardTabs: BoardTab[] = ["Raw outputs", "Provenance", "Evidence", "Model identity", "Recorded events", "Reproduce"];
const f = (n: number | null | undefined, d = 5) => (typeof n === "number" && Number.isFinite(n) ? n.toFixed(d) : "—");
const short = (v?: string) => (v ? `${v.slice(0, 12)}…${v.slice(-7)}` : "—");
const MODEL = "#4dd4dc", REF = "#d7e3e6", KNOWN = "#57dce5", LEARNED = "#a88bff", TOTAL = "#f2bc72";

function download(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a"); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export type BoardProps = {
  run: Run | null; models: Model[]; busy: boolean;
  frame: number; setFrame: (f: number) => void; playing: boolean; setPlaying: (p: boolean) => void;
  node: number; setNode: (n: number) => void; edge: number; setEdge: (e: number) => void;
  showReference: boolean; setShowReference: (v: boolean) => void; showForces: boolean; setShowForces: (v: boolean) => void;
  tab: BoardTab; setTab: (t: BoardTab) => void;
};

export default function ExperimentBoard(p: BoardProps) {
  const { run, frame, node, edge } = p;
  const view = useMemo(() => {
    if (!run) return null;
    const ep = errorField(run, "position"), ev = errorField(run, "velocity"), total = totalForce(run), t = run.trajectory;
    return { ep, ev, total, rms: rmsPerFrame(ep), rmse: rmseAll(ep), peak: peak(ep), n: nodeCount(run), edges: t.edges.length };
  }, [run]);

  useEffect(() => {
    if (!p.playing || !run) return;
    const timer = setInterval(() => p.setFrame(frame >= run.trajectory.time.length - 1 ? 0 : frame + 1), 65);
    return () => clearInterval(timer);
  }, [p.playing, run, frame]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!run || !view) {
    return (
      <section className="board board-empty">
        <div className="empty-scene"><div className="empty-orbit"><span /><span /><span /><span /></div>
          <div className="eyebrow">{p.busy ? "RUNNING INFERENCE" : "THE EXPERIMENT STAGE IS READY"}</div>
          <h2>Motion, with receipts.</h2>
          <p>Run a trained model to see its trajectory against the numerical reference, per-edge forces, error over time, raw outputs and a verifiable evidence bundle, all on one shared clock.</p></div>
      </section>
    );
  }
  const t = run.trajectory, last = t.time.length - 1, nodeIdx = Math.min(node, view.n - 1), edgeIdx = Math.min(Math.max(edge, 0), Math.max(0, view.edges - 1));
  const [ea, eb] = t.edges[edgeIdx] ?? [0, 0];
  const verified = run.verification?.checkpoint_matches_frozen_manifest;
  const stepBy = (d: number) => { p.setPlaying(false); p.setFrame(Math.max(0, Math.min(last, frame + d))); };
  const seek = (i: number) => { p.setPlaying(false); p.setFrame(i); };
  const recomputed = view.rmse, stored = run.metrics.position_rmse, consistent = Math.abs(recomputed - stored) < 1e-6;
  const info = p.models.find(m => m.id === run.model_id);

  return (
    <section className="board" data-testid="experiment-board" tabIndex={-1} onKeyDown={e => {
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.key === "ArrowRight") { e.preventDefault(); stepBy(1); } else if (e.key === "ArrowLeft") { e.preventDefault(); stepBy(-1); } else if (e.key === " " && tag !== "BUTTON" && tag !== "A" && tag !== "SUMMARY") { e.preventDefault(); p.setPlaying(!p.playing); }
    }}>
      <header className="board-head">
        <div className="board-id">
          <span className="eyebrow">MODEL EXPERIMENT · {run.regime} · {run.metadata.split.toUpperCase()} · TRAJECTORY {run.metadata.sample_index} · {last} STEPS</span>
          <h2 data-testid="board-model">{run.model_id}</h2>
          {laneOf(run) === "gauge" && <span className="lane-tag" data-testid="board-lane">Gauge study · data draw {run.metadata.draw} · {SETTING_LABEL[run.metadata.setting ?? "base"]} · {run.metadata.iterations} training iterations</span>}
        </div>
        <div className="board-badges">
          <span className="mode-pill" data-testid="mode-pill" title="The backend finished this run before returning it. Events are recorded after completion, not streamed.">EXECUTED RUN</span>
          <span className="run-id" data-testid="run-id" data-run-id={run.run_id} title={run.run_id}>{short(run.run_id)}</span>
          {verified ? <span className="evidence-verified" data-testid="verified-chip"><ShieldCheck size={15} /> checkpoint matches {manifestName(run)}</span>
            : <span className="evidence-unverified" data-testid="verified-chip"><TriangleAlert size={15} /> not manifest-verified (legacy run)</span>}
        </div>
      </header>

      <div className="board-top">
        <div className="board-stage">
          <div className="stage-chips"><span className="viewport-chip"><span className="cyan-dot" /> PREDICTION · TRAINED MODEL</span>{p.showReference && <span className="viewport-chip"><span className="white-dot" /> REFERENCE · NUMERICAL SOLVER</span>}</div>
          <div className="viewport">
            <Scene run={run} frame={frame} showReference={p.showReference} showForces={p.showForces} selected={nodeIdx} onSelect={p.setNode} selectedEdge={edgeIdx} onSelectEdge={p.setEdge} />
          </div>
          <div className="timeline">
            <div className="timeline-top">
              <button className="play-button" aria-label="Previous frame" onClick={() => stepBy(-1)}><ChevronLeft size={16} /></button>
              <button className="play-button" aria-label={p.playing ? "Pause" : "Play"} data-testid="play" onClick={() => p.setPlaying(!p.playing)}>{p.playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}</button>
              <button className="play-button" aria-label="Next frame" onClick={() => stepBy(1)}><ChevronRight size={16} /></button>
              <span className="timeline-time" data-testid="board-time">{f(t.time[frame], 2)} <span>/ {f(t.time[last], 2)} s</span></span>
              <input aria-label="Time position" type="range" min={0} max={last} value={frame} onChange={e => seek(Number(e.target.value))} />
              <span className="timeline-index">{String(frame).padStart(3, "0")} / {String(last).padStart(3, "0")}</span>
            </div>
            <div className="viewport-options">
              <label><input type="checkbox" checked={p.showReference} onChange={e => p.setShowReference(e.target.checked)} /> Reference overlay</label>
              <label><input type="checkbox" checked={p.showForces} onChange={e => p.setShowForces(e.target.checked)} /> Force ribbon and 3D forces</label>
              <span className="hint">Click a cart or a spring. Arrow keys step, space plays. Every chart below shares this clock.</span>
            </div>
          </div>
        </div>
        <aside className="board-side" aria-label="Run details">
          <div className="inspector-label"><span>ROLLOUT METRICS · THIS RUN</span><Activity size={15} /></div>
          <div className="metric-hero"><span className="eyebrow">POSITION RMSE</span><strong data-testid="position-rmse">{f(run.metrics.position_rmse, 6)}</strong><span>whole rollout, all nodes, position units</span></div>
          <div className="metric-grid">
            <div className="metric"><span className="eyebrow">VELOCITY RMSE</span><strong>{f(run.metrics.velocity_rmse)}</strong></div>
            <div className="metric"><span className="eyebrow">FINAL POSITION</span><strong>{f(run.metrics.final_position_rmse)}</strong></div>
            <div className="metric"><span className="eyebrow">PEAK ERROR</span><strong data-testid="peak-error">{f(view.peak.value, 5)}</strong><span className="metric-unit">node {view.peak.node + 1}, t={f(t.time[view.peak.frame], 2)} s</span></div>
            <div className="metric"><span className="eyebrow">FITTED STIFFNESS</span><strong>{f(run.metrics.fitted_k, 4)}</strong><span className="metric-unit">{run.metadata.variant === "M5" ? "total stiffness at rest" : "not the true k"}</span></div>
          </div>
          <div className={`consistency ${consistent ? "ok" : "bad"}`} data-testid="rmse-consistency">{consistent ? <ShieldCheck size={14} /> : <TriangleAlert size={14} />}<span>RMSE recomputed in your browser from the plotted arrays: {f(recomputed, 6)} {consistent ? "= stored value" : `≠ stored ${f(stored, 6)}`}</span></div>
          <div className="inspector-rule" />
          <div className="inspector-label"><span>SELECTED NODE · SYNCED</span><Layers3 size={15} /></div>
          <NodeReadout run={run} frame={frame} node={nodeIdx} />
        </aside>
      </div>

      <div className="board-charts">
        <div className="chart-col">
          <div className="chart-col-head">NODE {nodeIdx + 1} · TRAINED MODEL VS NUMERICAL REFERENCE</div>
          <SyncChart testId="chart-position" title="Position" unit="generalized units" time={t.time} frame={frame} onSeek={seek}
            series={[{ label: "reference", values: column(t.reference.position, nodeIdx), color: REF, dash: "5 4", width: 1.5 }, { label: "model", values: column(t.prediction.position, nodeIdx), color: MODEL }]} />
          <SyncChart testId="chart-velocity" title="Velocity" unit="generalized units / s" time={t.time} frame={frame} onSeek={seek}
            series={[{ label: "reference", values: column(t.reference.velocity, nodeIdx), color: REF, dash: "5 4", width: 1.5 }, { label: "model", values: column(t.prediction.velocity, nodeIdx), color: MODEL }]} />
        </div>
        <div className="chart-col">
          <div className="chart-col-head">ERROR OVER TIME · MODEL MINUS REFERENCE</div>
          <SyncChart testId="chart-error" title="Position error" unit="signed, node vs all-node RMS" time={t.time} frame={frame} onSeek={seek}
            series={[{ label: "all nodes RMS", values: view.rms, color: TOTAL, width: 2 }, { label: `node ${nodeIdx + 1}`, values: column(view.ep, nodeIdx), color: MODEL, width: 1.4 }]} />
          <ErrorHeatmap field={view.ep} time={t.time} frame={frame} node={nodeIdx} onPick={(i, j) => { seek(i); p.setNode(j); }} />
        </div>
        <div className="chart-col chart-wide">
          <div className="chart-col-head">EDGE {edgeIdx + 1} (NODES {ea + 1}–{eb + 1}) · FORCES EVALUATED ON THE MODEL&apos;S OWN PREDICTED STATES
            <span className="edge-chips" role="group" aria-label="Select edge">{t.edges.map((_, i) => <button key={i} className={i === edgeIdx ? "selected" : ""} aria-pressed={i === edgeIdx} onClick={() => p.setEdge(i)} data-testid={`edge-chip-${i}`}>{t.edges[i][0] + 1}–{t.edges[i][1] + 1}</button>)}</span></div>
          <SyncChart testId="chart-force" title="Edge force" unit="force units, known spring + learned residual" time={t.time} frame={frame} onSeek={seek} height={150} width={1000}
            series={[{ label: "known", values: column(t.forces.known, edgeIdx), color: KNOWN }, { label: "learned", values: column(t.forces.learned, edgeIdx), color: LEARNED }, { label: "total", values: column(view.total, edgeIdx), color: TOTAL, dash: "2 3", width: 2 }]}
            note="There is no reference force: the numerical solver supplies the reference motion only. Known is the assumed k̂·d spring term, learned is the network residual." />
          {p.showForces && <ForceRibbon run={run} frame={frame} edge={edgeIdx} onSeek={seek} onEdge={p.setEdge} />}
        </div>
      </div>

      <div className="board-tabs">
        <div className="tab-strip" role="tablist" aria-label="Experiment details" onKeyDown={e => { const k = boardTabs.indexOf(p.tab); const n = e.key === "ArrowRight" ? k + 1 : e.key === "ArrowLeft" ? k - 1 : e.key === "Home" ? 0 : e.key === "End" ? boardTabs.length - 1 : k; if (n !== k) { e.preventDefault(); e.stopPropagation(); const next = boardTabs[(n + boardTabs.length) % boardTabs.length]; p.setTab(next); (e.currentTarget.querySelector(`[data-tab="${next}"]`) as HTMLElement | null)?.focus(); } }}>{boardTabs.map(x => <button role="tab" data-tab={x} tabIndex={p.tab === x ? 0 : -1} aria-selected={p.tab === x} className={p.tab === x ? "selected" : ""} onClick={() => p.setTab(x)} key={x}>{x}</button>)}</div>
        <div className="board-tab-body">
          {p.tab === "Raw outputs" && <RawOutputs run={run} frame={frame} node={nodeIdx} edge={edgeIdx} total={view.total} ep={view.ep} ev={view.ev} onNode={p.setNode} onEdge={p.setEdge} />}
          {p.tab === "Provenance" && <ProvenanceSpine run={run} />}
          {p.tab === "Evidence" && <ArtifactsPanel run={run} />}
          {p.tab === "Model identity" && <Identity run={run} info={info} />}
          {p.tab === "Recorded events" && <div className="events">{run.events.map((e, i) => <div className="event" key={`${e.sequence}-${i}`}><span className="event-seq">{String(e.sequence).padStart(2, "0")}</span><span className={`event-level ${e.level.toLowerCase()}`}>{e.level}</span><span className="event-stage">{e.stage}</span><span className="event-message">{e.message}</span><time>{e.timestamp?.slice(11, 19)}</time></div>)}</div>}
          {p.tab === "Reproduce" && <ReproducePanel run={run} />}
        </div>
      </div>
    </section>
  );
}

function RawOutputs({ run, frame, node, edge, total, ep, ev, onNode, onEdge }: { run: Run; frame: number; node: number; edge: number; total: number[][]; ep: number[][]; ev: number[][]; onNode: (n: number) => void; onEdge: (e: number) => void }) {
  const t = run.trajectory;
  return (
    <div className="raw" data-testid="raw-outputs">
      <div className="raw-actions">
        <span className="eyebrow">RAW ARRAYS AT t = {f(t.time[frame], 3)} s · FRAME {frame}</span>
        <button data-testid="download-csv" onClick={() => download(`${run.run_id}_states.csv`, toCsv(run), "text/csv")}><Download size={14} /> States CSV (all frames)</button>
        <button data-testid="download-edges-csv" onClick={() => download(`${run.run_id}_edge_forces.csv`, edgesToCsv(run), "text/csv")}><Download size={14} /> Edge forces CSV</button>
        <button onClick={() => download(`${run.run_id}.json`, JSON.stringify(run, null, 1), "application/json")}><Download size={14} /> Run record JSON</button>
        <a href={bundleUrl(run.run_id)} download data-testid="raw-bundle-link"><Download size={14} /> Sealed evidence bundle (.zip)</a>
      </div>
      <div className="raw-tables">
        <table data-testid="raw-nodes"><thead><tr><th>node</th><th>model q</th><th>reference q</th><th>q error</th><th>model v</th><th>reference v</th><th>v error</th></tr></thead>
          <tbody>{t.prediction.position[frame]?.map((_, n) => <tr key={n} className={n === node ? "row-selected" : ""} onClick={() => onNode(n)}>
            <td>{n + 1}</td><td>{f(t.prediction.position[frame][n], 6)}</td><td>{f(t.reference.position[frame][n], 6)}</td><td>{f(ep[frame][n], 6)}</td>
            <td>{f(t.prediction.velocity[frame][n], 6)}</td><td>{f(t.reference.velocity[frame][n], 6)}</td><td>{f(ev[frame][n], 6)}</td></tr>)}</tbody></table>
        <table data-testid="raw-edges"><thead><tr><th>edge</th><th>known</th><th>learned</th><th>total</th></tr></thead>
          <tbody>{t.edges.map(([a, b], e) => <tr key={e} className={e === edge ? "row-selected" : ""} onClick={() => onEdge(e)}>
            <td>{a + 1}–{b + 1}</td><td>{f(t.forces.known[frame][e], 6)}</td><td>{f(t.forces.learned[frame][e], 6)}</td><td>{f(total[frame][e], 6)}</td></tr>)}</tbody></table>
      </div>
      <small>Browser downloads are convenience copies of the arrays above. The sealed evidence bundle is the one to cite: it carries the SHA-256 seal and recomputes on the server.</small>
    </div>
  );
}

function Identity({ run, info }: { run: Run; info?: Model }) {
  const pv = run.provenance;
  const rows: [string, string][] = [
    ["MODEL ID", run.model_id], ["FAMILY AND SEED", info ? `${info.variant}, optimizer seed ${info.seed}` : "not in the current registry"],
    ...(laneOf(run) === "gauge" ? [["STUDY", `Phase 22 gauge study, not part of the original 60. Data draw ${run.metadata.draw}, ${run.metadata.iterations} iterations, k learning rate x${run.metadata.k_lr_mult}`]] as [string, string][] : []),
    ["CHECKPOINT SHA-256", run.metadata.checkpoint_sha256], [laneOf(run) === "gauge" ? "GAUGE MANIFEST MATCH" : "FROZEN MANIFEST MATCH", run.verification ? (run.verification.checkpoint_matches_frozen_manifest ? "yes" : "NO") : "not recorded (legacy run)"],
    [laneOf(run) === "gauge" ? "BEST VALIDATION SCORE (SCALED, NOT COMPARABLE WITH THE ORIGINAL 60)" : "BEST VALIDATION MSE (TRAINING TIME)", f(info?.best_val_mse, 9)], ["FITTED STIFFNESS k̂", `${f(run.metrics.fitted_k, 5)} ${run.metadata.variant === "M5" ? "(gauge-fixed: the model's total stiffness at rest, right only if training has converged)" : "(a learned decomposition, not an identified physical constant)"}`],
    ["PREDICTION", pv ? `${pv.prediction.kind}, ${pv.prediction.integrator}, torch ${pv.prediction.torch}` : "—"], ["REFERENCE", pv ? `${pv.reference.kind}, ${pv.reference.solver}` : "—"],
    ["REFERENCE NOTE", pv?.reference.note ?? "—"], ["FORCE LAYOUT", pv ? `${pv.forces.layout}. known: ${pv.forces.known}. learned: ${pv.forces.learned}` : "—"],
    ["DATASET FILE SHA-256", run.metadata.dataset_sha256], ["EXECUTION", run.execution ?? "synchronous, finished before the response was returned"],
  ];
  return <dl className="identity-list" data-testid="identity">{rows.map(([k, v]) => <div key={k}><dt className="eyebrow">{k}</dt><dd title={v}>{v}</dd></div>)}</dl>;
}
