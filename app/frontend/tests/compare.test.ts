import test from "node:test";
import assert from "node:assert/strict";
import { compareGuard, deltaRows } from "../lib/compare.ts";
import { makeRun } from "./fixtures.ts";

const a = makeRun(), b = makeRun({ run_id: "b".repeat(32), model_id: "R2-M4-s11", metrics: { position_rmse: 0.02 } });

test("identical inputs allow a ranking", () => {
  const g = compareGuard(a, b);
  assert.ok(g.matched && g.canRank);
  assert.deepEqual(g.differences, []);
  assert.match(g.summary, /not a statistical result/);
  const rows = deltaRows(a, b, g);
  assert.equal(rows.find(r => r.key === "position_rmse")!.lowerIs, "a");
  assert.ok(Math.abs(rows[0].delta! - 0.01) < 1e-12 && Math.abs(rows[0].ratio! - 2) < 1e-12);
});

for (const [label, over] of [
  ["split", { metadata: { split: "ood_energy" } }],
  ["sample", { metadata: { sample_index: 4 } }],
  ["dataset", { metadata: { dataset_sha256: "9".repeat(64) } }],
  ["regime", { regime: "R3" }],
] as const) {
  test(`a different ${label} blocks the ranking`, () => {
    const g = compareGuard(a, makeRun({ run_id: "c".repeat(32), ...over }));
    assert.ok(!g.matched && !g.canRank && g.differences.length >= 1);
    assert.ok(deltaRows(a, makeRun({ ...over }), g).every(r => r.lowerIs === null));
    assert.match(g.summary, /No ranking is offered/);
  });
}

test("a different horizon is blocking", () => {
  const short = makeRun({ trajectory: { time: [0, 0.1], reference: { position: [[0, 1], [0.1, 1.1]], velocity: [[0, 0], [1, 1]] }, prediction: { position: [[0, 1], [0.1, 1.1]], velocity: [[0, 0], [1, 1]] } } });
  assert.ok(compareGuard(a, short).differences.some(d => d.key === "horizon"));
});

test("equal metadata but a different reference array is still blocked", () => {
  const t = JSON.parse(JSON.stringify(a.trajectory)); t.reference.position[2][1] += 1e-3;
  const g = compareGuard(a, makeRun({ trajectory: t }));
  assert.ok(!g.matched && g.differences[0].key === "reference");
});

test("unverified or unsealed runs match on inputs but cannot be ranked", () => {
  const legacy = makeRun({ run_id: "d".repeat(32), record_sha256: undefined, verification: undefined });
  const g = compareGuard(a, legacy);
  assert.ok(g.matched && !g.canRank && g.warnings.length === 2);
  assert.ok(deltaRows(a, legacy, g).every(r => r.lowerIs === null));
});

test("comparing a run with itself is flagged", () => {
  const g = compareGuard(a, a);
  assert.ok(!g.canRank && g.warnings.some(w => /same run/.test(w)));
});

test("non finite metrics produce null rows instead of NaN", () => {
  const bad = makeRun({ run_id: "e".repeat(32), metrics: { velocity_rmse: Number.NaN } });
  const row = deltaRows(a, bad, compareGuard(a, bad)).find(r => r.key === "velocity_rmse")!;
  assert.deepEqual([row.a, row.b, row.delta, row.lowerIs], [null, null, null, null]);
});
