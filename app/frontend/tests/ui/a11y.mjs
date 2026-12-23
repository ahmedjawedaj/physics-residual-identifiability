// Accessibility test: axe-core (no layout and no colour-contrast rules) on every view including populated Lab, Compare, Runs and every tab, real key events, CSS token contrast. Real backend, real SVG scene, jsdom DOM.
// Usage: node tests/ui/a11y.mjs http://127.0.0.1:8012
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
});

const dom = new JSDOM('<!doctype html><html lang="en"><body><div id="root"></div></body></html>', { url: "http://localhost/", pretendToBeVisual: true, runScripts: "outside-only" });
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
import fs from "node:fs";
const axeSrc = fs.readFileSync(require.resolve("axe-core/axe.min.js"), "utf8");
w.eval(axeSrc);
const VIEWS = ["Studio", "Lab", "Runs", "Compare", "Proof", "Monitor", "Research", "Learn"];
const AXE_OPTS = { runOnly: { type: "tag", values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "best-practice"] }, rules: { "color-contrast": { enabled: false }, region: { enabled: false } } };
const fmt = v => v.map(x => `${x.id} (${x.impact}): ${x.help}\n   ${x.nodes.slice(0, 3).map(n => n.target.join(" ")).join("\n   ")}`).join("\n");
const settle = ms => act(async () => { await sleep(ms); });
const key = (el, k) => act(async () => { el.dispatchEvent(new w.KeyboardEvent("keydown", { key: k, bubbles: true, cancelable: true })); });
let audits = 0;
async function audit(label) {
  const res = await w.axe.run(w.document.body, AXE_OPTS);
  audits++;
  assert.equal(res.violations.length, 0, `${label}: axe violations:\n` + fmt(res.violations));
}
const tabsOf = scope => qa('[role="tab"]', scope);
async function auditEveryTab(label, tablist) {
  const tabs = tabsOf(tablist);
  assert.ok(tabs.length >= 2, `${label}: tabs found`);
  for (let k = 0; k < tabs.length; k++) { await click(tabsOf(tablist)[k]); await settle(400); await audit(`${label} tab ${k + 1}`); }
}

await waitFor(() => /API online/.test(q('[data-testid="api-status"]')?.textContent ?? ""), "API online");
const current = () => q('nav[aria-label="Views"] button[aria-current="page"]')?.getAttribute("aria-label");

test("axe: Studio view, and its toggles expose their state", async () => {
  await nav("Studio"); await settle(1200);
  assert.equal(current(), "Studio");
  await audit("Studio");
  const modes = qa(".studio-modes button");
  assert.equal(modes.length, 2);
  assert.deepEqual(modes.map(b => b.getAttribute("aria-pressed")), ["true", "false"]);
  await click(modes[1]);
  assert.deepEqual(qa(".studio-modes button").map(b => b.getAttribute("aria-pressed")), ["false", "true"]);
  await audit("Studio pendulum");
  await click(qa(".studio-modes button")[0]);
  for (const g of ['[aria-label="Playback speed"]', '[aria-label="Integration method"]']) assert.equal(qa(`${g} button[aria-pressed="true"]`).length, 1, g);
});

test("axe: Lab view before any run", async () => { await nav("Lab"); await settle(1200); assert.equal(current(), "Lab"); await audit("Lab empty"); });

let ran = false;
test("axe: Lab with a finished run (real SVG scene), the board and every detail tab", async () => {
  await nav("Lab");
  await waitFor(() => qa("#regime option").length >= 4 && qa("#model option").length >= 1, "regimes and models");
  await choose(q("#regime"), "R2");
  await waitFor(() => qa("#model option").some(o => /M2/.test(o.textContent)), "R2 models");
  await choose(q("#model"), qa("#model option").find(o => /^M2/.test(o.textContent)).value);
  await click(q('[data-testid="run-experiment"]'));
  await waitFor(() => q('[data-testid="board-model"]') && q('[data-testid="node-0"]'), "board and scene", 90000);
  ran = true;
  await settle(600);
  await audit("Lab populated");
  await auditEveryTab("Lab detail", q('[role="tablist"][aria-label="Experiment details"]'));
});

test("keyboard: scene nodes are buttons that select with Enter and Space only", async () => {
  assert.ok(ran);
  const nodes = qa(".rig-node");
  assert.ok(nodes.length >= 3, "scene renders nodes");
  for (const n of nodes) { assert.equal(n.getAttribute("role"), "button"); assert.equal(n.getAttribute("tabindex"), "0"); assert.ok(n.getAttribute("aria-label")); }
  const pressed = () => qa(".rig-node").map(n => n.getAttribute("aria-pressed"));
  await key(qa(".rig-node")[1], "Enter");
  assert.deepEqual(pressed().map((v, i) => v === "true" ? i : -1).filter(i => i >= 0), [1]);
  await key(qa(".rig-node")[2], " ");
  assert.deepEqual(pressed().map((v, i) => v === "true" ? i : -1).filter(i => i >= 0), [2]);
  await key(qa(".rig-node")[0], "a");
  await key(qa(".rig-node")[0], "Tab");
  assert.deepEqual(pressed().map((v, i) => v === "true" ? i : -1).filter(i => i >= 0), [2], "other keys do not select");
  await audit("Lab after node selection");
  const chips = qa('[aria-label="Select edge"] button');
  assert.ok(chips.length >= 2 && chips.every(c => c.hasAttribute("aria-pressed")), "edge chips expose state");
});

test("axe: gauge lane in the Lab and the Monitor gauge fleet", async () => {
  await nav("Lab");
  await choose(q("#lane"), "gauge");
  await waitFor(() => qa("#gauge-model option").length === 5, "gauge methods");
  await audit("Lab gauge form");
  await choose(q("#lane"), "original");
  await nav("Monitor");
  await waitFor(() => q('[data-testid="fleet-gauge"]'), "fleet switch");
  await click(q('[data-testid="fleet-gauge"]'));
  await waitFor(() => q('[data-testid="gauge-fleet"]'), "gauge fleet", 60000);
  await audit("Monitor gauge fleet");
});

test("axe: Compare with a matched pair, and Runs with saved runs", async () => {
  assert.ok(ran);
  await nav("Compare");
  await waitFor(() => q("#pair-model") && qa("#pair-model option").length > 1, "pair candidates");
  await choose(q("#pair-model"), qa("#pair-model option").find(o => /M4|P25|M0|M1|M3/.test(o.textContent) && o.value).value);
  await click(q('[data-testid="run-pair"]'));
  await waitFor(() => q('[data-testid="compare-guard"]'), "guard", 90000);
  await settle(600);
  await audit("Compare with pair");
  await nav("Runs"); await waitFor(() => qa("main tbody tr, main li, main [data-testid^='run-row']").length >= 1 || q("main"), "runs"); await settle(800);
  await audit("Runs with saved runs");
});

test("axe and real key events: Proof tabs form a roving tablist with a tabpanel", async () => {
  await nav("Proof");
  await waitFor(() => q('[data-testid="proof-card"]'), "proof card");
  const list = q('[role="tablist"][aria-label="Regimes"]');
  const panel = q('[role="tabpanel"]');
  assert.ok(panel && tabsOf(list).every(t => t.getAttribute("aria-controls") === panel.id), "tabs control the panel");
  assert.equal(tabsOf(list).filter(t => t.tabIndex === 0).length, 1, "one tab stop");
  await audit("Proof R0");
  const before = tabsOf(list).findIndex(t => t.getAttribute("aria-selected") === "true");
  await key(tabsOf(list)[before], "ArrowRight");
  await settle(100);
  const after = tabsOf(list).findIndex(t => t.getAttribute("aria-selected") === "true");
  assert.equal(after, before + 1);
  assert.equal(document.activeElement, tabsOf(list)[after], "focus follows the selected tab");
  assert.equal(panel.getAttribute("aria-labelledby"), tabsOf(list)[after].id);
  await key(tabsOf(list)[after], "End"); await settle(100);
  assert.equal(document.activeElement, tabsOf(list)[tabsOf(list).length - 1]);
  await auditEveryTab("Proof", list);
});

test("axe: Monitor view, every tab, with arrow-key tab movement", async () => {
  await nav("Monitor"); await settle(2500); assert.equal(current(), "Monitor");
  const list = q('[role="tablist"][aria-label="Monitor sections"]');
  assert.ok(list && tabsOf(list).length === 3, "three monitor tabs");
  assert.equal(tabsOf(list).filter(t => t.tabIndex === 0).length, 1, "one tab stop");
  await audit("Monitor audit");
  await key(tabsOf(list)[0], "ArrowRight"); await settle(2500);
  assert.equal(tabsOf(list)[1].getAttribute("aria-selected"), "true");
  assert.equal(document.activeElement, tabsOf(list)[1], "focus follows the tab");
  await audit("Monitor stream");
  await key(tabsOf(list)[1], "End"); await settle(1200);
  assert.equal(tabsOf(list)[2].getAttribute("aria-selected"), "true");
  await audit("Monitor api");
  await key(tabsOf(list)[2], "Home"); await settle(600);
  assert.equal(tabsOf(list)[0].getAttribute("aria-selected"), "true");
});

test("axe: Research view and Learn view with every tab", async () => {
  await nav("Research"); await settle(1500); assert.equal(current(), "Research"); await audit("Research");
  await nav("Learn"); await settle(1200); assert.equal(current(), "Learn"); await audit("Learn");
  for (const list of qa('[role="tablist"]')) if (tabsOf(list).length >= 2) await auditEveryTab("Learn", list);
});

test("keyboard structure: no positive tabindex, every focusable control has an accessible name, no duplicate ids", async () => {
  for (const view of VIEWS) {
    await nav(view);
    await settle(600);
    assert.equal(qa("[tabindex]").filter(e => Number(e.getAttribute("tabindex")) > 0).length, 0, `${view}: positive tabindex`);
    const unnamed = qa("button, a[href], input, select, textarea, [role=button], [role=tab]").filter(e => !(e.getAttribute("aria-label") || e.getAttribute("aria-labelledby") || e.textContent.trim() || e.getAttribute("title") || (e.id && q(`label[for="${e.id}"]`)) || e.closest("label")));
    assert.equal(unnamed.length, 0, `${view}: unnamed controls ${unnamed.map(e => e.outerHTML.slice(0, 90)).join(" | ")}`);
    const ids = qa("[id]").map(e => e.id); const dup = ids.filter((x, i) => ids.indexOf(x) !== i);
    assert.deepEqual([...new Set(dup)], [], `${view}: duplicate ids`);
  }
});

test("keyboard: the eight view buttons are native buttons in the tab order and the skip link target exists", async () => {
  const btns = qa('nav[aria-label="Views"] button');
  assert.equal(btns.length, 8);
  for (const b of btns) { assert.ok(b.tabIndex >= 0, "reachable"); assert.equal(b.tagName, "BUTTON"); }
  const skip = q("a.skip-link"); assert.ok(skip && q(skip.getAttribute("href")), "skip link target exists");
});

function lum(hex) {
  const c = hex.replace("#", ""); const n = c.length === 3 ? c.split("").map(x => x + x).join("") : c;
  const v = [0, 2, 4].map(i => parseInt(n.slice(i, i + 2), 16) / 255).map(x => (x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4));
  return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
}
const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((m, n) => n - m); return (x + 0.05) / (y + 0.05); };
const cssText = () => fs.readFileSync(path.join(root, "app/styles.css"), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");

test("CSS design tokens: text colour tokens meet WCAG AA 4.5:1 on every background token (hard-coded colours are not covered)", async () => {
  const tok = {}; for (const m of cssText().matchAll(/--([a-z0-9-]+):\s*(#[0-9a-fA-F]{3,6})\b/g)) tok[m[1]] = m[2];
  const bgs = ["void", "canvas", "lift", "lift-2", "inset"].filter(k => tok[k]);
  const fgs = ["text", "secondary", "muted", "cyan", "violet", "amber", "red"].filter(k => tok[k]);
  assert.ok(bgs.length >= 3 && fgs.length >= 5, "tokens found");
  const bad = [], table = [];
  for (const f of fgs) for (const b of bgs) { const r = ratio(tok[f], tok[b]); table.push(`${f} on ${b}: ${r.toFixed(2)}`); if (r < 4.5) bad.push(`${f} ${tok[f]} on ${b} ${tok[b]} = ${r.toFixed(2)}`); }
  fs.writeFileSync(path.join(process.env.TMPDIR || "/tmp", "contrast_table.txt"), table.join("\n"));
  assert.equal(bad.length, 0, "below 4.5:1: " + bad.join("; "));
});

test("CSS: focus-visible outline covers every control type, nothing else removes outlines, reduced motion is declared", async () => {
  const css = cssText();
  const rule = css.match(/([^{}]*:focus-visible[^{}]*)\{[^}]*outline:\s*2px[^}]*\}/);
  assert.ok(rule, "focus-visible outline >= 2px");
  for (const sel of ["button", "input", "select", "textarea", "a", "summary", '[role="tab"]']) assert.ok(rule[1].includes(`${sel}:focus-visible`), `focus-visible covers ${sel}`);
  const removed = [...css.matchAll(/([^{}]+)\{[^}]*outline(?:-width)?:\s*(?:none|0)[^}]*\}/g)].map(m => m[1].trim());
  assert.deepEqual(removed.filter(s => ![".rig-node", ".board", ".workspace:focus"].includes(s)), [], "outline removed on unexpected selectors");
  assert.match(css, /\.rig-node:focus-visible rect\{[^}]*stroke/, "rig-node has its own visible focus style");
  assert.match(css, /prefers-reduced-motion:\s*reduce/, "reduced motion media query");
  assert.match(fs.readFileSync(path.join(root, "components/PhysicsStudio.tsx"), "utf8"), /prefers-reduced-motion: reduce[\s\S]{0,120}setRunning\(false\)/, "Studio starts paused when reduced motion is requested");
});

test("no console errors or React warnings were emitted during the whole run", async () => {
  assert.ok(audits >= 20, `audits executed: ${audits}`);
  // Two kinds of noise come from the harness, not the app: act() warnings (timers and fetches settle between awaited acts) and axe probing canvas in jsdom. Every other console error fails the run.
  const real = errors.filter(e => !/not wrapped in act|Not implemented: HTMLCanvasElement/.test(e));
  console.log(`# console.error calls: ${errors.length}, act-only: ${errors.length - real.length}`);
  assert.deepEqual(real, [], "console.error calls other than act warnings:\n" + real.slice(0, 5).join("\n---\n"));
});

test.after(async () => {
  await act(async () => root_.unmount());
  console.error = realError;
  console.log(`# audits ${audits}\n# tests ${passed + failed}\n# pass ${passed}\n# fail ${failed}`);
  setTimeout(() => process.exit(failed ? 1 : 0), 100);
});
