// Component-level browser test: the real page, real fetch, real backend, jsdom DOM. No WebGL, no layout, no CSS.
// Usage: node tests/ui/run.mjs http://127.0.0.1:8012
import { build } from "esbuild";
import { JSDOM } from "jsdom";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";
import assert from "node:assert/strict";
import baseTest from "node:test";

let passed = 0, failed = 0;
const test = Object.assign((name, fn) => baseTest(name, async () => { try { await fn(); passed++; } catch (e) { failed++; throw e; } }), { after: baseTest.after });
const api = process.argv[2] || "http://127.0.0.1:8012";
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const out = path.join(process.env.TMPDIR || "/tmp", "physcope_ui_bundle.cjs");

await build({
  entryPoints: [path.join(root, "tests/ui/entry.tsx")], outfile: out, bundle: true, platform: "node", format: "cjs", jsx: "automatic", logLevel: "error",
  alias: { "@": root }, define: { "process.env.NEXT_PUBLIC_API_BASE_URL": JSON.stringify(api), "process.env.NODE_ENV": '"development"' },
  plugins: [{ name: "stub-scene", setup(b) { b.onResolve({ filter: /^\.\/Scene$/ }, () => ({ path: path.join(root, "tests/ui/SceneStub.tsx") })); } }],
});

const dom = new JSDOM('<!doctype html><html lang="en"><body><div id="root"></div></body></html>', { url: "http://localhost/", pretendToBeVisual: true });
const w = dom.window;
const errors = [];
for (const k of ["window", "document", "HTMLElement", "Element", "Node", "Event", "KeyboardEvent", "MouseEvent", "getComputedStyle", "MutationObserver", "HTMLInputElement", "HTMLSelectElement", "SVGElement"]) globalThis[k] = w[k];
Object.defineProperty(globalThis, "navigator", { value: w.navigator, configurable: true });
Object.defineProperty(globalThis, "localStorage", { value: w.localStorage, configurable: true });
globalThis.requestAnimationFrame = cb => setTimeout(() => cb(Date.now()), 16);
globalThis.cancelAnimationFrame = id => clearTimeout(id);
globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
w.matchMedia = w.matchMedia || (() => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} }));
globalThis.IS_REACT_ACT_ENVIRONMENT = true;
const realError = console.error;
console.error = (...a) => { errors.push(a.map(String).join(" ")); };

const require = createRequire(import.meta.url);
const { React, createRoot, Home, act } = require(out);
const container = document.getElementById("root");
const root_ = createRoot(container);
await act(async () => { root_.render(React.createElement(Home)); });

const sleep = ms => new Promise(r => setTimeout(r, ms));
const q = (sel, scope = document) => scope.querySelector(sel);
const qa = (sel, scope = document) => [...scope.querySelectorAll(sel)];
const byText = (sel, text, scope = document) => qa(sel, scope).find(e => e.textContent.trim() === text || e.getAttribute("aria-label") === text);
async function waitFor(fn, what, ms = 60000) {
  const t0 = Date.now(); let last;
  for (;;) {
    await act(async () => { await sleep(40); });
    try { const v = fn(); if (v) return v; } catch (e) { last = e; }
    if (Date.now() - t0 > ms) throw new Error(`timed out waiting for ${what}${last ? `: ${last.message}` : ""}`);
  }
}
const click = async el => { assert.ok(el, "element to click exists"); await act(async () => { el.click(); }); };
async function choose(el, value) {
  await act(async () => { Object.getOwnPropertyDescriptor(w.HTMLSelectElement.prototype, "value").set.call(el, value); el.dispatchEvent(new w.Event("change", { bubbles: true })); });
}
const nav = name => click(qa('nav[aria-label="Views"] button').find(b => b.getAttribute("aria-label") === name));
const getJson = async p => (await fetch(api + p)).json();

test("page loads, API is online and the navigation is accessible", async () => {
  await waitFor(() => /API online/.test(q('[data-testid="api-status"]')?.textContent ?? ""), "API online");
  const buttons = qa('nav[aria-label="Views"] button');
  assert.deepEqual(buttons.map(b => b.getAttribute("aria-label")), ["Studio", "Lab", "Runs", "Compare", "Proof", "Monitor", "Research", "Learn"]);
  assert.equal(buttons.filter(b => b.getAttribute("aria-current") === "page").length, 1);
  const skip = q("a.skip-link"); assert.ok(skip && q(skip.getAttribute("href")), "skip link target exists");
});

let runA;
test("Lab: a streamed run shows the stored numbers, progress events and a consistent recomputed RMSE", async () => {
  await nav("Lab");
  await waitFor(() => qa("#regime option").length >= 4 && qa("#model option").length >= 1, "regimes and models");
  await choose(q("#regime"), "R2");
  await waitFor(() => qa("#model option").some(o => /M2/.test(o.textContent)), "R2 models");
  await choose(q("#model"), qa("#model option").find(o => /^M2/.test(o.textContent)).value);
  await click(q('[data-testid="run-experiment"]'));
  await waitFor(() => q('[data-testid="board-model"]'), "board");
  const id = q('[data-testid="run-id"]').getAttribute("data-run-id");
  runA = await getJson(`/api/runs/${id}`);
  assert.equal(q('[data-testid="position-rmse"]').textContent, runA.metrics.position_rmse.toFixed(6));
  assert.ok(qa('[data-testid="live-log"] li').length >= 3, "progress events were shown");
  assert.match(q('[data-testid="rmse-consistency"]').className, /\bok\b/);
  assert.match(q('[data-testid="verified-chip"]').textContent, /matches frozen manifest/);
  assert.ok(q('[data-testid="force-ribbon"]'), "force ribbon renders");
  assert.match(q('[data-testid="ribbon-summary"]').textContent, /Learned share of edge force over \d+ frames/);
});

test("Provenance spine: unknown until the server verifies, then ok", async () => {
  await click(byText('[role="tab"]', "Provenance"));
  await waitFor(() => q('[data-testid="provenance-spine"]'), "spine");
  assert.equal(q('[data-testid="spine-verdict"]').textContent.trim(), "Chain not checked");
  for (const id of ["dataset", "dataset-manifest", "checkpoint", "checkpoint-manifest", "reference", "record"]) assert.equal(q(`[data-testid="spine-${id}"]`).dataset.status, "ok", id);
  await click(q('[data-testid="spine-verify"]'));
  await waitFor(() => q('[data-testid="spine-verdict"]').textContent.trim() === "Chain ok", "chain ok after verification");
  assert.equal(q('[data-testid="spine-server-verify"]').dataset.status, "ok");
});

test("tab strip supports arrow keys and keeps one tab in the tab order", async () => {
  const strip = q('[role="tablist"][aria-label="Experiment details"]');
  const selected = () => qa('[role="tab"]', strip).filter(t => t.getAttribute("aria-selected") === "true").map(t => t.dataset.tab);
  assert.deepEqual(selected(), ["Provenance"]);
  await act(async () => { q('[aria-selected="true"]', strip).dispatchEvent(new w.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true })); });
  assert.deepEqual(selected(), ["Evidence"]);
  await act(async () => { q('[aria-selected="true"]', strip).dispatchEvent(new w.KeyboardEvent("keydown", { key: "Home", bubbles: true })); });
  assert.deepEqual(selected(), ["Raw outputs"]);
  assert.equal(qa('[role="tab"]', strip).filter(t => t.tabIndex === 0).length, 1);
});

test("Compare: a matched pair is rankable and shows one lower marker per metric", async () => {
  await nav("Compare");
  await waitFor(() => q("#pair-model") && qa("#pair-model option").length > 1, "pair candidates");
  const other = qa("#pair-model option").find(o => /M4|P25|M0|M1|M3/.test(o.textContent) && o.value);
  await choose(q("#pair-model"), other.value);
  await click(q('[data-testid="run-pair"]'));
  await waitFor(() => q('[data-testid="compare-guard"]'), "guard", 90000);
  const g = q('[data-testid="compare-guard"]');
  assert.equal(g.dataset.canRank, "true");
  assert.match(g.textContent, /not a statistical result/);
  for (const k of ["position_rmse", "velocity_rmse", "joint_rmse", "final_position_rmse"]) assert.equal((q(`[data-testid="delta-${k}"]`).textContent.match(/· lower/g) || []).length, 1, k);
});

test("Compare: different inputs block the ranking and show no winner", async () => {
  await nav("Lab");
  await act(async () => { const s = q("#sample"); Object.getOwnPropertyDescriptor(w.HTMLInputElement.prototype, "value").set.call(s, "1"); s.dispatchEvent(new w.Event("input", { bubbles: true })); });
  await click(q('[data-testid="run-experiment"]'));
  await waitFor(() => q('[data-testid="run-id"]')?.getAttribute("data-run-id") !== runA.run_id && !q('[data-testid="run-experiment"]').disabled, "second run");
  await nav("Compare");
  const sel = await waitFor(() => q("#compare") && qa("#compare option").length > 1 && q("#compare"), "compare options");
  await choose(sel, qa("#compare option").find(o => /sample 0/.test(o.textContent)).value);
  const g = await waitFor(() => q('[data-testid="compare-guard"]'), "guard");
  assert.equal(g.dataset.canRank, "false");
  assert.match(g.textContent, /trajectory index/);
  assert.match(g.textContent, /No ranking is offered/);
  assert.equal(qa('[data-testid^="delta-"]').filter(r => /· lower/.test(r.textContent)).length, 0);
});

test("Proof mode: four regimes, tests only where the protocol froze them, numbers come from the API", async () => {
  await nav("Proof");
  await waitFor(() => q('[data-testid="proof-card"]'), "proof card");
  assert.deepEqual(qa('[role="tab"][data-testid^="proof-tab-"]').map(t => t.dataset.testid), ["proof-tab-R0", "proof-tab-R1", "proof-tab-R2", "proof-tab-R3"]);
  assert.match(q('[data-testid="proof-mismatch"]').textContent, /exactly the known linear spring/);
  assert.equal(q('[data-testid="proof-tests"]'), null);
  assert.match(q('[data-testid="proof-card"]').textContent, /No frozen-protocol paired test covers this regime/);
  await click(q('[data-testid="proof-tab-R1"]'));
  await waitFor(() => q('[data-testid="proof-tests"]'), "R1 tests");
  assert.match(q('[data-testid="proof-tests"]').textContent, /Holm-adjusted p = /);
  const study = await getJson("/api/research/original/R1");
  const m0 = study.models.find(m => m.model === "M0").mean_q_rmse_50;
  const row = qa('[data-testid="proof-observations"] tbody tr').find(r => r.querySelector("th").textContent.startsWith("M0"));
  const shown = Number(row.children[2].textContent);
  assert.ok(Math.abs(shown - m0) / m0 < 0.01, `shown ${shown} vs api ${m0}`);
  assert.match(q('[data-testid="proof-provenance"]').textContent, /10 of 14 frozen-protocol tests rejected/);
  await act(async () => { q('[data-testid="proof-mode"]').dispatchEvent(new w.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true })); });
  assert.equal(q('[data-testid="proof-tab-R2"]').getAttribute("aria-selected"), "true");
});

test("Research extras: Phase 21, official benchmarks and D1 render from the stored summaries", async () => {
  await nav("Research");
  await waitFor(() => q('[data-testid="phase21-count"]') && q('[data-testid="official"]') && q('[data-testid="d1"]'), "extras", 60000);
  assert.match(q('[data-testid="phase21-count"]').textContent, /10 of 14 frozen-protocol tests rejected at 0\.05 after Holm/);
  assert.doesNotMatch(q('[data-testid="phase21-count"]').textContent, /disagrees/);
  assert.equal(qa('[data-testid="phase21"] tbody tr').length, 14);
  assert.match(q('[data-testid="d1"]').textContent, /all checks pass/);
  assert.match(q('[data-testid="official"]').textContent, /official-code-generated data, not the official file/);
});

test("Research: the validation-selected penalty panel shows the stored study and its numbers equal the analysis file", async () => {
  await nav("Research");
  await waitFor(() => q('[data-testid="ta-validation"]'), "ta panel", 60000);
  const lead = q('[data-testid="ta-validation-lead"]').textContent;
  assert.match(lead, /In R1 and R2 validation chose no penalty \(plain M2\) in all 5 seeds/);
  assert.match(lead, /In R0 and R3 it chose a large penalty and recovered the stiffness/);
  assert.doesNotMatch(lead, /disagree/);
  const rows = qa('[data-testid="ta-validation"] tbody tr').slice(0, 4);
  assert.equal(rows.length, 4);
  const fs = await import("node:fs");
  const file = JSON.parse(fs.readFileSync(path.resolve(root, "../../runs/phase22/analysis/TA_FEEDBACK_ANALYSIS.json"), "utf8")).part_c_fresh_seed_validation_sweep;
  for (const reg of ["R1", "R2"]) {
    const r = rows.find(x => x.querySelector("th").textContent === reg);
    assert.equal(r.children[2].textContent, file[reg].validation_selected_mean_stiffness_error.toFixed(3));
    assert.equal(r.children[3].textContent, "no");
    assert.match(r.children[1].textContent, /plain M2 × 5/);
    assert.match(r.children[4].textContent, /5 of 5 seeds on all four splits/);
  }
  for (const reg of ["R0", "R3"]) assert.equal(rows.find(x => x.querySelector("th").textContent === reg).children[3].textContent, "yes");
  assert.equal(qa('[data-testid="ta-validation"] details tbody tr').length, 20);
  const fileAll = JSON.parse(fs.readFileSync(path.resolve(root, "../../runs/phase22/analysis/TA_FEEDBACK_ANALYSIS.json"), "utf8")).part_d_scaled_check_r1_r2;
  assert.match(q('[data-testid="ta-scaled-lead"]').textContent, /width 64, 720 updates, 1000 training trajectories/);
  const srows = qa('[data-testid="ta-scaled"] tbody tr');
  assert.equal(srows.length, 2);
  for (const reg of ["R1", "R2"]) {
    const r = srows.find(x => x.querySelector("th").textContent === reg);
    assert.equal(r.children[2].textContent, fileAll[reg].validation_selected_mean_stiffness_error.toFixed(3));
    assert.equal(r.children[3].textContent, `${fileAll[reg].validation_selected_stiffness_wrong_runs} of 5`);
  }
  assert.match(srows.find(x => x.querySelector("th").textContent === "R1").children[1].textContent, /plain M2 × 5/);
  assert.match(srows.find(x => x.querySelector("th").textContent === "R2").children[1].textContent, /penalty 0.001 × 4/);
  assert.match(q('[data-testid="ta-validation"]').textContent, /not a pre-registration/);
});

test("Research gauge lab: displayed numbers equal the API, the dial and selectors work, exploratory rows are labelled", async () => {
  await nav("Research");
  await waitFor(() => q('[data-testid="gauge-lab"] [data-testid="gauge-fitted-k"]'), "gauge lab", 60000);
  const lab = async (setting, regime, method, k) => getJson(`/api/research/phase22/lab?setting=${setting}&regime=${regime}&method=${method}&k_init=${k}`);
  await choose(q('[data-testid="gauge-regime"]'), "R2");
  await click(q('[data-testid="gauge-kinit-0.3"]'));
  let api0 = await lab("base", "R2", "M2", 0.3);
  await waitFor(() => q('[data-testid="gauge-fitted-k"]').textContent === api0.means.fitted_k.toFixed(4), "base M2 R2 cell");
  assert.ok(Number(q('[data-testid="gauge-fitted-k"]').textContent) < 0.5, "M2 fitted k follows the low start");
  assert.ok(Math.abs(Number(q('[data-testid="gauge-keff"]').textContent) - 1) < 0.06, "identified k stays near the generator value");
  assert.match(q('[data-testid="gauge-dep-M2"]').textContent, /follows the starting value/);
  assert.match(q('[data-testid="gauge-dep-M5"]').textContent, /M5 slope/);
  await choose(q('[data-testid="gauge-setting"]'), "tuned");
  await waitFor(() => !q('[data-testid="gauge-dep-M4"]'), "tuned setting drops M4");
  await choose(q('[data-testid="gauge-method"]'), "M5");
  api0 = await lab("tuned", "R2", "M5", 0.3);
  await waitFor(() => q('[data-testid="gauge-fitted-k"]').textContent === api0.means.fitted_k.toFixed(4), "tuned M5 R2 cell");
  assert.match(q('[data-testid="gauge-dep-M5"]').textContent, /set by data/);
  const dial = q('[data-testid="gauge-dial"]');
  await act(async () => { Object.getOwnPropertyDescriptor(w.HTMLInputElement.prototype, "value").set.call(dial, "0"); dial.dispatchEvent(new w.Event("input", { bubbles: true })); });
  await waitFor(() => q('[data-testid="gauge-dial-scale"]').textContent === "x0", "dial at 0");
  const rm = api0.geometric_mean_knockout_rmse50;
  assert.equal(q('[data-testid="gauge-dial-rmse"]').textContent, rm[0].toFixed(4));
  assert.ok(Number(q('[data-testid="gauge-dial-factor"]').textContent) > 10, "removing the residual raises the error a lot");
  assert.equal(qa('[data-testid="gauge-fb"] tbody tr').length, 14);
  assert.equal(qa('[data-testid="gauge-exploratory"] tbody tr').length, 48);
  assert.equal(qa('[data-testid="gauge-dose"] tbody tr').length, 5);
  assert.ok(Number(q('[data-testid="gauge-hpi-data"]').textContent) < 0.5, "data-weighted index shown");
  assert.match(q('[data-testid="gauge-exploratory"] caption').textContent, /no confirmatory claim/);
  assert.match(q('[data-testid="gauge-lab"]').textContent, /matches hash written at analysis time/);
});

test("Runs: the durable registry lists the runs this test created and can open one", async () => {
  await nav("Runs");
  await waitFor(() => qa('[data-testid="registry-panel"] .registry-list li').length >= 3, "registry rows");
  const total = (await getJson("/api/registry/runs")).total;
  assert.match(q('[data-testid="registry-panel"] h2').textContent, new RegExp(`${total} runs? indexed`));
  assert.ok(qa(".registry-status").every(e => /sealed, seal matches/.test(e.textContent)));
  await click(q('[data-testid="registry-panel"] .registry-list button'));
  await waitFor(() => q('[data-testid="experiment-board"]'), "board opened from registry");
  // The form must follow the opened run, so pressing Run repeats what is on screen.
  const first = (await getJson("/api/registry/runs?limit=1")).runs[0];
  await waitFor(() => q("#regime")?.value === first.regime, "regime follows the opened run");
  assert.equal(q("#model").value, first.model_id);
  assert.equal(q("#split").value, first.split);
  assert.equal(String(q("#sample").value), String(first.sample_index));
  assert.equal(String(q("#horizon").value), String(first.horizon));
  // The reproduce command must name the address the page is served from, not the port stored when the run was made.
  await click(byText('[role="tab"]', "Reproduce"));
  await waitFor(() => q('[data-testid="reproduce-curl"]'), "reproduce command");
  const curl = q('[data-testid="reproduce-curl"]').textContent;
  assert.match(curl, /^curl -s -X POST http:\/\/localhost\/api\/runs /);
  assert.ok(!/:8012/.test(curl), "no hardcoded port 8012");
});

test("Runs: re-index reads the files and the integrity check then reads in plain words", async () => {
  await nav("Runs");
  await waitFor(() => q('[data-testid="registry-reindex"]'), "re-index button");
  await click(q('[data-testid="registry-reindex"]'));
  await waitFor(() => q('[data-testid="registry-reindex-note"]'), "re-index note");
  assert.match(q('[data-testid="registry-reindex-note"]').textContent, /never changed/);
  await waitFor(() => /Index matches the files on disk/.test(q('[data-testid="registry-integrity-result"]')?.textContent || ""), "integrity summary");
});

test("Monitor: audit numbers equal the API, the stream replays, telemetry records this session", async () => {
  await nav("Monitor");
  await waitFor(() => q('[data-testid="audit-panel"]'), "audit panel", 60000);
  const audit = await getJson("/api/monitor/audit");
  assert.equal(q('[data-testid="audit-models"] strong').textContent, String(audit.summary.models));
  assert.equal(q('[data-testid="audit-wrong"] strong').textContent, String(audit.summary.reported_wrong));
  assert.equal(q('[data-testid="audit-flagged"] strong').textContent, String(audit.summary.flagged));
  assert.equal(q('[data-testid="audit-false"] strong').textContent, String(audit.summary.false_flags));
  assert.ok(audit.summary.false_flags === 0 && audit.summary.effective_wrong === 0, "stored model audit has no false flags");
  assert.equal(qa('[data-testid="audit-table"] tbody tr').length, audit.rows.filter(r => r.reported_k !== null && r.variant !== "M0").length);
  await click(q('[data-testid="audit-filter-wrong"]'));
  assert.equal(qa('[data-testid="audit-table"] tbody tr').length, audit.rows.filter(r => r.variant !== "M0" && r.reported_wrong).length);
  assert.equal(q('[data-testid="audit-filter-wrong"]').getAttribute("aria-pressed"), "true");
  assert.match(q('[data-testid="audit-findings"]').textContent, /hybrid checkpoints report a stiffness/);
  await click(q('[data-testid="mon-tab-stream"]'));
  await waitFor(() => q('[data-testid="stream-false"]'), "stream tiles", 90000);
  const st = await getJson("/api/monitor/stream?model_id=R2-M2-s11&shift_split=ood_energy&n=20");
  assert.equal(q('[data-testid="stream-false"] strong').textContent, `${st.summary.false_alarms} of ${st.summary.healthy_count}`);
  assert.equal(q('[data-testid="stream-detect"] strong').textContent, `${st.summary.detections} of ${st.summary.shifted_count}`);
  assert.equal(qa('[data-testid="trend-onestep"] circle').length, st.points.filter(p => p.alarm).length);
  assert.ok(st.summary.false_alarms === 0 && st.summary.detections > 0, "R2 plain hybrid: no false alarm, some detection");
  await choose(q('[data-testid="stream-shift"]'), "ood_size");
  await waitFor(() => q('[data-testid="stream-findings"]') && /shifted/.test(q('[data-testid="stream-findings"]').textContent), "replay after change", 90000);
  await click(q('[data-testid="mon-tab-api"]'));
  await waitFor(() => q('[data-testid="api-table"]'), "telemetry table", 30000);
  const tel = await getJson("/api/monitor/telemetry");
  assert.ok(tel.total_requests >= 5 && qa('[data-testid="api-table"] tbody tr').length >= 3, "telemetry saw this session's calls");
  assert.ok(tel.routes.some(r => r.route === "/api/monitor/audit"), "audit route recorded");
  assert.ok(tel.routes.every(r => r.count > 0 && r.p50_ms !== null));
});

let runM5;
test("Gauge lane in the Lab: M5 runs live, is labelled as another study, and its numbers equal the API", async () => {
  await nav("Lab");
  assert.equal(q("#lane").value, "original", "the original 60 stay the default");
  assert.equal(q("#gauge-model"), null);
  await choose(q("#lane"), "gauge");
  await choose(q("#regime"), "R3");
  await waitFor(() => qa("#gauge-model option").length === 5, "gauge methods");
  assert.equal(q("#model"), null, "the original model list is not offered at the same time");
  assert.equal(q("#gauge-model").value, "M5|base");
  assert.equal(qa("#draw option").length, 10);
  assert.match(q('[data-testid="lane-note"]').textContent, /not part of the original 60.*180 iterations.*160/);
  await choose(q("#gauge-model"), "M5|tuned");
  await choose(q("#draw"), "301004");
  const before = q('[data-testid="run-id"]')?.getAttribute("data-run-id");
  await click(q('[data-testid="run-experiment"]'));
  await waitFor(() => q('[data-testid="run-id"]') && q('[data-testid="run-id"]').getAttribute("data-run-id") !== before && !q('[data-testid="run-experiment"]').disabled, "M5 run");
  runM5 = await getJson(`/api/runs/${q('[data-testid="run-id"]').getAttribute("data-run-id")}`);
  assert.equal(runM5.model_id, "R3-M5-d301004-k10");
  assert.equal(q('[data-testid="board-model"]').textContent, runM5.model_id);
  assert.equal(q('[data-testid="position-rmse"]').textContent, runM5.metrics.position_rmse.toFixed(6));
  assert.match(q('[data-testid="rmse-consistency"]').className, /\bok\b/);
  assert.match(q('[data-testid="board-lane"]').textContent, /Gauge study.*301004.*k rate x10.*180 training iterations/);
  assert.match(q('[data-testid="verified-chip"]').textContent, /matches gauge model manifest/);
  assert.ok(Math.abs(runM5.metrics.fitted_k - 1.3) < 0.03, "tuned M5 recovers the total stiffness 1.30 in R3");
  await click(byText('[role="tab"]', "Provenance"));
  await waitFor(() => q('[data-testid="spine-verify"]'), "spine");
  assert.match(q('[data-testid="spine-checkpoint-manifest"]').textContent, /Gauge model manifest/);
  await click(q('[data-testid="spine-verify"]'));
  await waitFor(() => q('[data-testid="spine-verdict"]').textContent.trim() === "Chain ok", "M5 chain ok after server verification");
  await click(byText('[role="tab"]', "Model identity"));
  await waitFor(() => /Phase 22 gauge study, not part of the original 60/.test(q('[data-testid="identity"]')?.textContent ?? ""), "identity names the study");
});

test("Gauge lane in Compare: same-draw pairs rank, an original run against M5 never does", async () => {
  await nav("Compare");
  await waitFor(() => qa("#pair-model option").length === 5, "four same-draw partners and the prompt");
  assert.ok(qa("#pair-model option").slice(1).every(o => o.value.includes("-d301004")), "only this draw is offered");
  await choose(q("#pair-model"), "R3-M2-d301004");
  await click(q('[data-testid="run-pair"]'));
  await waitFor(() => q('[data-testid="compare-guard"]')?.dataset.canRank === "true", "matched gauge pair", 90000);
  assert.match(q('[data-testid="compare-notes"]').textContent, /Training settings differ/);
  const sel = q("#compare"), original = qa("#compare option").find(o => /-s11/.test(o.textContent));
  assert.ok(original, "an original run is in the list");
  await choose(sel, original.value);
  await waitFor(() => q('[data-testid="compare-guard"]')?.dataset.canRank === "false", "mixed studies are blocked");
  assert.match(q('[data-testid="compare-guard"]').textContent, /model study: gauge study vs original 60/);
  assert.equal(qa('[data-testid^="delta-"]').filter(r => /· lower/.test(r.textContent)).length, 0);
});

test("Pair maker: a pick that no longer fits the run on screen is cleared and cannot be started", async () => {
  await nav("Compare");
  assert.equal(q("#pair-model").value, "R3-M2-d301004");
  await nav("Lab"); await choose(q("#draw"), "301005");
  const before = q('[data-testid="run-id"]').getAttribute("data-run-id");
  await click(q('[data-testid="run-experiment"]'));
  await waitFor(() => q('[data-testid="run-id"]')?.getAttribute("data-run-id") !== before && !q('[data-testid="run-experiment"]').disabled, "run on another draw");
  await nav("Compare");
  assert.equal(q("#pair-model").value, "");
  assert.equal(q('[data-testid="run-pair"]').disabled, true);
});

test("Gauge lane: opening a saved M5 run restores its study, method and draw, and an original run switches back", async () => {
  const open = async id => {
    await nav("Runs");
    const page = await getJson("/api/registry/runs?limit=20"), at = page.runs.findIndex(r => r.run_id === id);
    assert.ok(at >= 0, "run is on the first registry page");
    await waitFor(() => qa('[data-testid="registry-panel"] .registry-list button').length > at, "registry rows");
    await click(qa('[data-testid="registry-panel"] .registry-list button')[at]);
    await waitFor(() => q('[data-testid="run-id"]')?.getAttribute("data-run-id") === id, "run opened");
  };
  await nav("Lab"); await choose(q("#gauge-model"), "M4|base"); await choose(q("#draw"), "301000"); await choose(q("#regime"), "R0");
  await open(runM5.run_id);
  assert.deepEqual([q("#lane").value, q("#regime").value, q("#gauge-model").value, q("#draw").value], ["gauge", "R3", "M5|tuned", "301004"]);
  await open(runA.run_id);
  assert.deepEqual([q("#lane").value, q("#model").value, q("#gauge-model")], ["original", runA.model_id, null]);
});

test("Monitor gauge fleet: M5 numbers equal the API, the blind spot is stated, the original counts stay on their own page", async () => {
  await nav("Monitor");
  await waitFor(() => q('[data-testid="audit-panel"]'), "original audit first");
  await click(q('[data-testid="fleet-gauge"]'));
  await waitFor(() => q('[data-testid="gauge-fleet"]'), "gauge fleet", 60000);
  assert.equal(q('[data-testid="audit-panel"]'), null);
  const a = await getJson("/api/gauge/audit");
  for (const regime of ["R1", "R3", "R0", "R2"]) {
    await click(q(`[data-testid="gauge-fleet-${regime}"]`));
    assert.equal(qa('[data-testid="gauge-fleet-table"] tbody tr').length, 5);
    assert.equal(qa('[data-testid="gauge-fleet-chart"] circle').length, 50);
    for (const g of a.groups.filter(x => x.regime === regime)) {
      const cells = qa("td", q(`[data-testid="gauge-row-${g.variant}-${g.setting}"]`)).map(c => c.textContent);
      assert.ok(Math.abs(Number(cells[0]) - g.mean_reported_k) < 6e-4, `${regime} ${g.variant} k`);
      assert.equal(cells[3], `${g.reported_wrong} of ${g.models}`);
      assert.equal(cells[5], g.geomean_test_position_rmse_50.toExponential(2));
    }
  }
  assert.match(q('[data-testid="gauge-blind-spot"]').textContent, /can never flag/);
  assert.match(q('[data-testid="gauge-fleet-findings"]').textContent, /exploratory/);
  await click(q('[data-testid="mon-tab-stream"]'));
  await waitFor(() => q('[data-testid="stream-false"]'), "stream tiles", 90000);
  await choose(q('[data-testid="stream-lane"]'), "gauge");
  const want = await getJson("/api/monitor/stream?model_id=R2-M5-d301000&shift_split=ood_energy&n=20");
  await waitFor(() => q('[data-testid="stream-detect"] strong').textContent === `${want.summary.detections} of 20` && !q(".mon-busy"), "M5 stream", 90000);
  assert.equal(q('[data-testid="stream-seed"]'), null);
  assert.equal(q('[data-testid="stream-result"]').dataset.modelId, "R2-M5-d301000");
  // A slow answer for the previous model must not replace the current one, and an error must not leave old numbers on screen.
  const realFetch = globalThis.fetch;
  try {
    globalThis.fetch = (u, o) => (String(u).includes("model_id=R2-M2-s11") ? new Promise(r => setTimeout(r, 2500)).then(() => realFetch(u, o)) : realFetch(u, o));
    await choose(q('[data-testid="stream-lane"]'), "original");
    await click(q('[data-testid="stream-run"]'));
    await choose(q('[data-testid="stream-lane"]'), "gauge");
    await waitFor(() => q('[data-testid="stream-result"]')?.dataset.modelId === "R2-M5-d301000" && !q(".mon-busy"), "M5 again", 90000);
    await act(async () => { await sleep(5500); });
    assert.equal(q('[data-testid="stream-result"]').dataset.modelId, "R2-M5-d301000");
    globalThis.fetch = (u, o) => (String(u).includes("/api/monitor/stream") ? Promise.resolve(new Response('{"detail":"gauge model manifest unavailable"}', { status: 503 })) : realFetch(u, o));
    await choose(q('[data-testid="stream-draw"]'), "301003");
    await waitFor(() => /503/.test(q('[data-testid="stream-panel"] [role="alert"]')?.textContent ?? ""), "error shown");
    assert.equal(q('[data-testid="stream-result"]'), null, "no stale numbers under an error");
  } finally { globalThis.fetch = realFetch; }
  assert.ok(q('[data-testid="stream-draw"]'));
});

test("Proof: the M5 chapter equals the API in every regime and R3 is described correctly", async () => {
  await nav("Proof");
  await waitFor(() => q('[data-testid="proof-card"]'), "proof");
  const a = await getJson("/api/gauge/audit");
  for (const regime of ["R0", "R1", "R2", "R3"]) {
    await click(q(`[data-testid="proof-tab-${regime}"]`));
    await waitFor(() => q('[data-testid="gauge-story-table"]'), "M5 chapter", 60000);
    const shown = qa('[data-testid="gauge-story-table"] tbody tr').map(r => [r.children[0].textContent, r.children[1].textContent]);
    assert.deepEqual(shown, a.groups.filter(g => g.regime === regime).map(g => [`${g.variant} ${g.setting === "base" ? "base" : "k rate x10"}`, g.mean_reported_k.toFixed(3)]));
    assert.equal(qa('[data-testid="gauge-story-tests"] p').length, regime === "R1" || regime === "R2" ? 3 : 0, `${regime} tests`);
  }
  assert.match(q('[data-testid="proof-mismatch"]').textContent, /extra stiffness of 0\.3 on every spring/);
  assert.equal(qa('[data-testid="proof-observations"] tbody tr').length, 5, "the original table still has M0 to M4 only");
  await click(q('[data-testid="proof-tab-R1"]'));
  assert.match(q('[data-testid="gauge-story-tests"]').textContent, /Slope 0\.21 \(M2 0\.88\).*3\.5 times\. M5 is lower in 0 of 10 draws/);
});

test("Learn: M5 is introduced, explained and runs live in its own table", async () => {
  await nav("Learn");
  await waitFor(() => q('[data-testid="story-m5"]'), "M5 in the model list", 60000);
  const step = n => click(qa(".proof-menu button")[n]);
  await step(2);
  await waitFor(() => q('[data-testid="gauge-story-table"]'), "M5 chapter", 60000);
  await step(3);
  await click(q('[data-testid="story-live-gauge"]'));
  await waitFor(() => qa('[data-testid="story-live-table"] tbody tr').length === 3, "three gauge runs", 90000);
  assert.deepEqual(qa('[data-testid="story-live-table"] tbody tr').map(r => r.children[0].textContent), ["R2-M2-d301000", "R2-M5-d301000", "R2-M5-d301000-k10"]);
  assert.ok(qa('[data-testid="story-live-table"] tbody tr').every(r => /matches gauge model manifest/.test(r.textContent)));
  await click(q('[data-testid="story-live-run"]'));
  await waitFor(() => /R2-M0-s11/.test(q('[data-testid="story-live-table"]')?.textContent ?? "") && qa('[data-testid="story-live-table"] tbody tr').length === 3, "original runs replace them", 90000);
  assert.doesNotMatch(q('[data-testid="story-live-table"]').textContent, /d301000/);
});

test("static accessibility checks over the whole rendered page", async () => {
  for (const view of ["Studio", "Lab", "Runs", "Compare", "Proof", "Monitor", "Research", "Learn"]) {
    await nav(view); await act(async () => { await sleep(150); });
    const bad = [];
    for (const b of qa("button")) if (!(b.textContent.trim() || b.getAttribute("aria-label") || b.getAttribute("title"))) bad.push(`button without a name: ${b.outerHTML.slice(0, 90)}`);
    for (const i of qa("input, select")) { const id = i.id; const ok = i.getAttribute("aria-label") || (id && q(`label[for="${id}"]`)) || i.closest("label"); if (!ok) bad.push(`${i.tagName} without a label: ${i.outerHTML.slice(0, 90)}`); }
    for (const s of qa('svg[role="img"]')) if (!s.getAttribute("aria-label")) bad.push("svg role=img without aria-label");
    const ids = qa("[id]").map(e => e.id); if (new Set(ids).size !== ids.length) bad.push("duplicate ids");
    for (const t of qa('[role="tablist"]')) if (qa('[role="tab"][aria-selected="true"]', t).length !== 1) bad.push("tablist without exactly one selected tab");
    assert.deepEqual(bad, [], `${view}: ${bad.join("; ")}`);
  }
});

test("the browser console stayed clean", () => {
  const real = errors.filter(e => !/not wrapped in act|ReactDOMTestUtils/.test(e));
  assert.deepEqual(real, []);
});

test.after(async () => {
  await act(async () => root_.unmount());
  console.log(`# tests ${passed + failed}\n# pass ${passed}\n# fail ${failed}`);
  setTimeout(() => process.exit(failed ? 1 : 0), 100); // health polling timers would keep the loop alive
});
