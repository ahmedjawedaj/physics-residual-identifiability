/** The Provenance Spine: the ordered chain from data file to sealed run, each link with an honest status. */
import type { Run, VerifyReport } from "./api";
import { laneOf } from "./gauge_models.ts";

export type SpineStatus = "ok" | "fail" | "unknown";
export type SpineStep = { id: string; label: string; value: string; status: SpineStatus; detail: string };

/** Same limit the backend applies before it accepts a run (main.py, compute). */
const PARITY_LIMIT = 2e-5;
const hex64 = (v?: string) => typeof v === "string" && /^[0-9a-f]{64}$/.test(v);

export function spineSteps(run: Run, report?: VerifyReport | null): SpineStep[] {
  const v = run.verification, steps: SpineStep[] = [], gauge = laneOf(run) === "gauge";
  steps.push({ id: "dataset", label: "Dataset file", value: run.metadata.dataset_sha256, status: hex64(run.metadata.dataset_sha256) ? "ok" : "fail", detail: "SHA-256 of the evaluation data file the run read." });
  steps.push({ id: "dataset-manifest", label: "Frozen dataset manifest", value: v?.expected_state_sha256 ?? "", status: !v ? "unknown" : v.dataset_state_matches_frozen_manifest ? "ok" : "fail", detail: v ? (v.dataset_state_matches_frozen_manifest ? "The dataset state equals the frozen manifest entry." : "The dataset state differs from the frozen manifest.") : "Legacy run: no manifest check was recorded." });
  steps.push({ id: "checkpoint", label: "Checkpoint", value: run.metadata.checkpoint_sha256, status: hex64(run.metadata.checkpoint_sha256) ? "ok" : "fail", detail: "SHA-256 of the trained weights that produced the prediction." });
  steps.push({ id: "checkpoint-manifest", label: gauge ? "Gauge model manifest" : "Frozen checkpoint manifest", value: v?.checkpoint_manifest_sha256 ?? "", status: !v ? "unknown" : v.checkpoint_matches_frozen_manifest ? "ok" : "fail", detail: v ? (v.checkpoint_matches_frozen_manifest ? (gauge ? "The checkpoint equals its gauge manifest entry, which is the hash written when the model was trained." : "The checkpoint equals the frozen manifest entry.") : "The checkpoint differs from the frozen manifest.") : "Legacy run: no manifest check was recorded." });
  const parity = v?.reference_parity_max_abs ?? run.metrics.reference_parity_max_abs;
  steps.push({ id: "reference", label: "Reference parity", value: typeof parity === "number" ? parity.toExponential(2) : "", status: typeof parity !== "number" ? "unknown" : parity <= PARITY_LIMIT ? "ok" : "fail", detail: "Largest absolute gap between the stored reference and an independent recomputation." });
  steps.push({ id: "record", label: "Run record seal", value: run.record_sha256 ?? "", status: hex64(run.record_sha256) ? "ok" : "unknown", detail: hex64(run.record_sha256) ? "SHA-256 over the canonical run record." : "Legacy record without a seal." });
  if (report) steps.push({ id: "server-verify", label: "Server re-verification", value: report.status, status: report.status === "verified" ? "ok" : "fail", detail: report.checks.map(c => `${c.ok ? "pass" : "FAIL"}: ${c.name}`).join(", ") || (report.note ?? "") });
  else steps.push({ id: "server-verify", label: "Server re-verification", value: "not run", status: "unknown", detail: "Press verify to recompute the seal and trajectory on the server." });
  return steps;
}

/** The spine as a whole: fail dominates, then unknown, otherwise ok. */
export function spineVerdict(steps: SpineStep[]): SpineStatus {
  if (steps.some(s => s.status === "fail")) return "fail";
  if (steps.some(s => s.status === "unknown")) return "unknown";
  return "ok";
}
