import test from "node:test";
import assert from "node:assert/strict";
import { column, edgesToCsv, errorField, niceAxis, peak, rmseAll, rmsPerFrame, toCsv, totalForce } from "../lib/series.ts";

const run: any = { trajectory: {
  time: [0, 0.1, 0.2],
  prediction: { position: [[0, 1], [0.5, 1.5], [1, 2]], velocity: [[0, 0], [1, 1], [2, 2]] },
  reference: { position: [[0, 1], [0.4, 1.5], [1, 2.3]], velocity: [[0, 0], [1, 1.5], [2, 2]] },
  forces: { known: [[1, 2], [3, 4], [5, 6]], learned: [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]] },
  edges: [[0, 1], [1, 2]] } };

test("error field is model minus reference", () => {
  const e = errorField(run);
  assert.ok(Math.abs(e[1][0] - 0.1) < 1e-12 && Math.abs(e[2][1] + 0.3) < 1e-12 && e[0][0] === 0);
  assert.deepEqual(column(e, 0).length, 3);
});

test("rmse over all frames and nodes matches the hand computation", () => {
  const e = errorField(run);
  assert.ok(Math.abs(rmseAll(e) - Math.sqrt((0.01 + 0.09) / 6)) < 1e-12);
  assert.ok(Math.abs(rmsPerFrame(e)[2] - Math.sqrt(0.09 / 2)) < 1e-12);
});

test("peak finds the largest absolute error with its frame and node", () => {
  assert.deepEqual({ ...peak(errorField(run)), value: Number(peak(errorField(run)).value.toFixed(6)) }, { value: 0.3, frame: 2, node: 1 });
});

test("total force is known plus learned", () => {
  assert.ok(Math.abs(totalForce(run)[2][1] - 6.6) < 1e-12);
});

test("csv has one row per frame and node and round-trips values", () => {
  const rows = toCsv(run).trim().split("\n");
  assert.equal(rows.length, 1 + 3 * 2);
  const cells = rows[4].split(",").map(Number);
  assert.equal(cells[1], 2);
  assert.ok(Math.abs(cells[4] - 0) < 1e-12);
  assert.equal(edgesToCsv(run).trim().split("\n").length, 1 + 3 * 2);
});

test("nice axis covers the data and includes whole ticks", () => {
  const a = niceAxis([-0.0123, 0.0871]);
  assert.ok(a.min <= -0.0123 && a.max >= 0.0871 && a.ticks.length >= 3);
  const flat = niceAxis([2, 2]);
  assert.ok(flat.min < 2 && flat.max > 2);
});
