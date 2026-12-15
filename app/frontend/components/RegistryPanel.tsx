"use client";
import { useCallback, useEffect, useState } from "react";
import { ArrowRight, Database, RotateCcw, TriangleAlert } from "lucide-react";
import { getRegistry, getRegistryIntegrity, getRun, rebuildRegistry, type RegistryPage, type RegistryRow, type Run } from "@/lib/api";

const fmt = (x: number | null) => (typeof x === "number" && Number.isFinite(x) ? x.toFixed(5) : "—");
const short = (v?: string | null) => (v ? `${v.slice(0, 8)}…${v.slice(-4)}` : "—");
const STATUS_TEXT: Record<string, string> = { sealed_ok: "sealed, seal matches", seal_failed: "SEAL FAILED", legacy_unsealed: "legacy, no seal" };

/** The durable run index. Rows come from the backend registry, so they survive a cleared browser and a restarted server. */
export default function RegistryPanel({ onOpen }: { onOpen: (r: Run) => void }) {
  const [page, setPage] = useState<RegistryPage | null>(null), [rows, setRows] = useState<RegistryRow[]>([]), [regime, setRegime] = useState(""), [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [integrity, setIntegrity] = useState<Record<string, unknown> | null>(null), [opening, setOpening] = useState(""), [note, setNote] = useState("");
  const load = useCallback(async (cursor?: string) => {
    setBusy(true); setError("");
    try { const p = await getRegistry({ regime, status, limit: 20, cursor }); setPage(p); setRows(old => (cursor ? [...old, ...p.runs] : p.runs)); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }, [regime, status]);
  useEffect(() => { load(); }, [load]);
  const open = async (id: string) => { setOpening(id); try { onOpen(await getRun(id)); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setOpening(""); } };
  const check = async () => { try { setIntegrity(await getRegistryIntegrity()); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } };
  const reindex = async () => {
    setBusy(true); setError("");
    try { const r = await rebuildRegistry(); setIntegrity(await getRegistryIntegrity()); setNote(`Re-indexed ${r.indexed} run files. Run files and seals were only read, never changed.`); await load(); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  };
  return (
    <section className="registry" data-testid="registry-panel" aria-label="Durable run registry">
      <div className="registry-head"><h2><Database size={17} /> Durable registry <small>{page ? `${page.total} run${page.total === 1 ? "" : "s"} indexed` : ""}</small></h2>
        <div className="registry-filters">
          <label>Regime <select value={regime} onChange={e => setRegime(e.target.value)}><option value="">all</option>{["R0", "R1", "R2", "R3"].map(r => <option key={r}>{r}</option>)}</select></label>
          <label>Seal <select value={status} onChange={e => setStatus(e.target.value)}><option value="">all</option><option value="sealed_ok">sealed</option><option value="seal_failed">seal failed</option><option value="legacy_unsealed">legacy</option></select></label>
          <button onClick={check} data-testid="registry-integrity">Check index against files</button>
          <button onClick={reindex} disabled={busy} data-testid="registry-reindex">Re-index from files</button></div></div>
      {error && <div className="verify-report fail" role="alert"><TriangleAlert size={14} /> {error}</div>}
      {integrity && <IntegritySummary report={integrity} />}
      {note && <div className="verify-report" data-testid="registry-reindex-note" role="status">{note}</div>}
      {!rows.length && !busy && !error && <div className="state-card">No indexed runs match. Execute a model in the Lab to create one.</div>}
      <ul className="registry-list">{rows.map(r => (
        <li key={r.run_id}><button onClick={() => open(r.run_id)} disabled={opening === r.run_id} aria-label={`Open run ${r.model_id} ${r.split ?? ""} sample ${r.sample_index ?? ""}`}>
          <span className="run-badge">{r.regime}</span>
          <span><strong>{r.model_id}</strong><small>{r.split ?? "?"} / trajectory {r.sample_index ?? "?"} · {r.horizon ?? "?"} steps · {short(r.run_id)}</small></span>
          <span className={`registry-status ${r.status}`}>{STATUS_TEXT[r.status] ?? r.status}</span>
          <span className="run-score">{fmt(r.position_rmse)}<small>position RMSE</small></span>{opening === r.run_id ? <RotateCcw size={16} className="spin" /> : <ArrowRight size={18} />}</button></li>))}</ul>
      {page?.next_cursor && <button className="registry-more" onClick={() => load(page.next_cursor!)} disabled={busy}>{busy ? "Loading…" : "Load more"}</button>}
    </section>
  );
}

/** Plain-language reading of the integrity report. The raw JSON stays available underneath. */
function IntegritySummary({ report }: { report: Record<string, unknown> }) {
  const problems = Array.isArray(report.problems) ? (report.problems as { problem?: string }[]) : [];
  const missing = problems.filter(p => p.problem === "not_indexed").length;
  const other = problems.length - missing;
  const ok = report.ok === true;
  return (
    <div className={`verify-report ${ok ? "ok" : "fail"}`} data-testid="registry-integrity-result" role="status">
      <strong>{ok ? "Index matches the files on disk." : "Index and files differ."}</strong>{" "}
      {String(report.indexed ?? "?")} runs indexed, {String(report.files_on_disk ?? "?")} run files on disk.
      {missing > 0 && <> {missing} older run file{missing === 1 ? " is" : "s are"} not in the index yet. Use Re-index from files to add {missing === 1 ? "it" : "them"}. This only reads the files.</>}
      {other > 0 && <> {other} other problem{other === 1 ? "" : "s"}, see the raw report.</>}
      <details><summary>Raw report</summary><pre className="registry-integrity">{JSON.stringify(report, null, 1)}</pre></details>
    </div>
  );
}
