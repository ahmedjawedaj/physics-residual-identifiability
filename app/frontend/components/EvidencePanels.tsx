"use client";
import { useEffect, useState } from "react";
import { Download, ShieldAlert, ShieldCheck, RotateCcw, Copy } from "lucide-react";
import { bundleUrl, verifyRun, type Run, type VerifyReport } from "@/lib/api";

const num = (n: number | null | undefined, d = 5) => (typeof n === "number" && Number.isFinite(n) ? n.toFixed(d) : "—");

function Cell({ label, value, ok }: { label: string; value: string; ok?: boolean }) {
  return (
    <div className="data-cell">
      <span className="eyebrow">{label}{ok === undefined ? "" : ok ? " · MATCHES FROZEN MANIFEST" : " · DOES NOT MATCH"}</span>
      <code title={value}>{value}</code>
    </div>
  );
}

export function ArtifactsPanel({ run }: { run: Run }) {
  const [report, setReport] = useState<VerifyReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => { setReport(null); setError(""); }, [run.run_id]);
  const verification = run.verification;
  const verify = async () => {
    setBusy(true); setError("");
    try { setReport(await verifyRun(run.run_id)); }
    catch (err) { setError(err instanceof Error ? err.message : String(err)); }
    finally { setBusy(false); }
  };
  return (
    <div className="artifacts">
      <div className="data-grid">
        <Cell label="RUN ID" value={run.run_id} />
        <Cell label="RECORD SEAL (SHA-256)" value={run.record_sha256 ?? "legacy record: not sealed"} />
        <Cell label="CHECKPOINT SHA-256" value={run.metadata.checkpoint_sha256} ok={verification?.checkpoint_matches_frozen_manifest} />
        <Cell label="DATASET SHA-256" value={run.metadata.dataset_sha256} />
        <Cell label="DATASET STATE (SHA-256)" value={verification?.expected_state_sha256 ?? "not recorded in this legacy run"} ok={verification?.dataset_state_matches_frozen_manifest} />
        <Cell label="CHECKPOINT MANIFEST (SHA-256)" value={verification?.checkpoint_manifest_sha256 ?? "not recorded in this legacy run"} />
        <Cell label="INPUT" value={`${run.metadata.split} · trajectory ${run.metadata.sample_index} · ${run.trajectory.time.length - 1} steps`} />
        <Cell label="REFERENCE PARITY (MAX ABS)" value={num(run.metrics.reference_parity_max_abs, 9)} />
      </div>
      <div className="artifact-actions">
        <button data-testid="verify-run" onClick={verify} disabled={busy}>
          {busy ? <RotateCcw size={15} className="spin" /> : <ShieldCheck size={15} />} Verify by recomputing
        </button>
        <a data-testid="bundle-link" href={bundleUrl(run.run_id)} download><Download size={15} /> Download evidence bundle (.zip)</a>
        <span>Verification reruns the checkpoint and the DOP853 reference and compares them with this record.</span>
      </div>
      {error && <div className="verify-report fail" role="alert"><ShieldAlert size={15} /> {error}</div>}
      {report && (
        <div className={`verify-report ${report.status === "verified" ? "pass" : "fail"}`} data-testid="verify-report" role="status">
          <strong>{report.status === "verified" ? <ShieldCheck size={15} /> : <ShieldAlert size={15} />} {report.status.toUpperCase()}{report.sealed ? "" : " · legacy record without a seal"}</strong>
          <ul>{report.checks.map(c => <li key={c.name} className={c.ok ? "ok" : "bad"}><span>{c.ok ? "pass" : "FAIL"}</span> {c.name.replaceAll("_", " ")}<small>{c.detail}</small></li>)}</ul>
          {report.note && <small>{report.note}</small>}
        </div>
      )}
    </div>
  );
}

export function ReproducePanel({ run }: { run: Run }) {
  const [copied, setCopied] = useState(false);
  const request = run.request ?? { regime: run.regime, model_id: run.model_id, split: run.metadata.split, sample_index: run.metadata.sample_index, horizon: run.trajectory.time.length - 1 };
  const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:3000";
  // The stored curl names the port the backend had when the run was made. Show the address this page is served from (the proxy forwards /api), so the command works on any port. The stored record is not edited.
  const curl = (run.reproduce?.curl ?? `curl -s -X POST http://127.0.0.1:8012/api/runs -H 'Content-Type: application/json' -d '${JSON.stringify(request)}'`).replace(/http:\/\/(127\.0\.0\.1|localhost):\d+/, origin);
  const copy = async () => {
    try { await navigator.clipboard.writeText(curl); setCopied(true); setTimeout(() => setCopied(false), 1600); } catch { setCopied(false); }
  };
  return (
    <div className="reproduce-panel">
      <span className="eyebrow">REPRODUCTION REQUEST</span>
      <code data-testid="reproduce-curl">{curl}</code>
      <div className="artifact-actions"><button onClick={copy}><Copy size={15} /> {copied ? "Copied" : "Copy command"}</button></div>
      <span>The same request on the same frozen checkpoint and data must return the same checkpoint and dataset hashes and trajectories that agree to 1e-6. Differences across machines or library versions are possible and should be reported, not hidden.</span>
    </div>
  );
}

/** What one node and one moment look like: state, error and the forces on its edges. */
export function NodeReadout({ run, frame, node }: { run: Run | null; frame: number; node: number }) {
  if (!run) return <div className="node-readout empty"><span>Select a node after running an experiment.</span></div>;
  const t = run.trajectory;
  const pq = t.prediction.position[frame]?.[node], rq = t.reference.position[frame]?.[node];
  const pv = t.prediction.velocity[frame]?.[node], rv = t.reference.velocity[frame]?.[node];
  const known = t.forces.known[frame] ?? [], learned = t.forces.learned[frame] ?? [];
  const edges = t.edges.map(([a, b], i) => ({ a, b, i })).filter(e => e.a === node || e.b === node);
  return (
    <div className="node-readout" data-testid="node-readout">
      <div className="readout-title">NODE {String(node + 1).padStart(2, "0")} · t = {num(t.time[frame], 2)} s</div>
      <table>
        <thead><tr><th scope="col"><span className="sr-only">quantity</span></th><th title="trained model output">model</th><th title="numerical reference (DOP853)">reference</th><th title="model minus reference">diff</th></tr></thead>
        <tbody>
          <tr><td>position</td><td>{num(pq, 5)}</td><td>{num(rq, 5)}</td><td>{num(pq !== undefined && rq !== undefined ? pq - rq : null, 5)}</td></tr>
          <tr><td>velocity</td><td>{num(pv, 5)}</td><td>{num(rv, 5)}</td><td>{num(pv !== undefined && rv !== undefined ? pv - rv : null, 5)}</td></tr>
        </tbody>
      </table>
      <div className="readout-title">FORCES ON ITS EDGES (per edge, on predicted states)</div>
      <table>
        <thead><tr><th>edge</th><th><span className="force-swatch known" /> known</th><th><span className="force-swatch learned" /> learned</th></tr></thead>
        <tbody>{edges.map(e => <tr key={e.i}><td>{e.a + 1}–{e.b + 1}</td><td>{num(known[e.i], 4)}</td><td>{num(learned[e.i], 4)}</td></tr>)}</tbody>
      </table>
    </div>
  );
}
