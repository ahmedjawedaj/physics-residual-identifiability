"use client";
import { useEffect, useState } from "react";
import { Check, CircleHelp, Copy, RotateCcw, ShieldCheck, X } from "lucide-react";
import type { Run, VerifyReport } from "@/lib/api";
import { verifyRun } from "@/lib/api";
import { spineSteps, spineVerdict, type SpineStatus } from "@/lib/provenance";

const ICON = { ok: Check, fail: X, unknown: CircleHelp } as const;
const WORD: Record<SpineStatus, string> = { ok: "ok", fail: "failed", unknown: "not checked" };
const short = (v: string) => (v.length > 22 ? `${v.slice(0, 12)}…${v.slice(-7)}` : v);

/** The chain from data file to sealed run. Status is always written as a word as well as an icon. */
export default function ProvenanceSpine({ run }: { run: Run }) {
  const [report, setReport] = useState<VerifyReport | null>(null), [busy, setBusy] = useState(false), [error, setError] = useState(""), [copied, setCopied] = useState("");
  useEffect(() => { setReport(null); setError(""); }, [run.run_id]);
  const steps = spineSteps(run, report), verdict = spineVerdict(steps);
  const verify = async () => { setBusy(true); setError(""); try { setReport(await verifyRun(run.run_id)); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); } };
  const copy = async (id: string, value: string) => { try { await navigator.clipboard.writeText(value); setCopied(id); setTimeout(() => setCopied(""), 1400); } catch { setCopied(""); } };
  return (
    <section className="spine" data-testid="provenance-spine" aria-label="Provenance spine">
      <div className="spine-head">
        <span className={`spine-verdict ${verdict}`} data-testid="spine-verdict" role="status"><ShieldCheck size={15} /> Chain {WORD[verdict]}</span>
        <button onClick={verify} disabled={busy} data-testid="spine-verify">{busy ? <RotateCcw size={14} className="spin" /> : <ShieldCheck size={14} />} Verify on the server</button>
      </div>
      {error && <div className="verify-report fail" role="alert">{error}</div>}
      <ol className="spine-list">
        {steps.map(s => { const Icon = ICON[s.status]; return (
          <li key={s.id} className={`spine-step ${s.status}`} data-testid={`spine-${s.id}`} data-status={s.status}>
            <span className="spine-node" aria-hidden="true"><Icon size={13} /></span>
            <div><strong>{s.label}</strong> <em>{WORD[s.status]}</em>
              {s.value && <code title={s.value}>{short(s.value)}</code>}
              {s.value.length > 22 && <button className="spine-copy" aria-label={`Copy ${s.label} value`} onClick={() => copy(s.id, s.value)}><Copy size={12} /> {copied === s.id ? "copied" : "copy"}</button>}
              <small>{s.detail}</small></div>
          </li>); })}
      </ol>
    </section>
  );
}
