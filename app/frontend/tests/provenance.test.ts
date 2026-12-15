import test from "node:test";
import assert from "node:assert/strict";
import { spineSteps, spineVerdict } from "../lib/provenance.ts";
import { makeRun } from "./fixtures.ts";

const ids = (s: ReturnType<typeof spineSteps>) => s.map(x => x.id);

test("a verified sealed run is ok until the server check has run", () => {
  const s = spineSteps(makeRun());
  assert.deepEqual(ids(s), ["dataset", "dataset-manifest", "checkpoint", "checkpoint-manifest", "reference", "record", "server-verify"]);
  assert.equal(s.find(x => x.id === "server-verify")!.status, "unknown");
  assert.equal(spineVerdict(s), "unknown");
  const done = spineSteps(makeRun(), { run_id: "x", status: "verified", sealed: true, checks: [{ name: "seal", ok: true, detail: "" }] });
  assert.equal(spineVerdict(done), "ok");
});

test("a checkpoint that differs from the manifest fails the whole spine", () => {
  const r = makeRun(); r.verification.checkpoint_matches_frozen_manifest = false;
  const s = spineSteps(r);
  assert.equal(s.find(x => x.id === "checkpoint-manifest")!.status, "fail");
  assert.equal(spineVerdict(s), "fail");
});

test("legacy runs are unknown, never silently ok", () => {
  const s = spineSteps(makeRun({ verification: undefined, record_sha256: undefined, metrics: { reference_parity_max_abs: undefined } }));
  for (const id of ["dataset-manifest", "checkpoint-manifest", "record", "reference"]) assert.equal(s.find(x => x.id === id)!.status, "unknown", id);
});

test("a malformed hash fails and a large reference gap fails", () => {
  assert.equal(spineSteps(makeRun({ metadata: { dataset_sha256: "xyz" } })).find(x => x.id === "dataset")!.status, "fail");
  const r = makeRun(); r.verification.reference_parity_max_abs = 1e-3;
  assert.equal(spineSteps(r).find(x => x.id === "reference")!.status, "fail");
});

test("a failed server report fails the spine and lists the failing check", () => {
  const s = spineSteps(makeRun(), { run_id: "x", status: "failed", sealed: true, checks: [{ name: "seal", ok: false, detail: "" }, { name: "trajectory", ok: true, detail: "" }] });
  const last = s[s.length - 1];
  assert.equal(last.status, "fail");
  assert.match(last.detail, /FAIL: seal/);
  assert.equal(spineVerdict(s), "fail");
});
