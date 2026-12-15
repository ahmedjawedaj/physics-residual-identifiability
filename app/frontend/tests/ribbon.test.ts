import test from "node:test";
import assert from "node:assert/strict";
import { learnedShare, ribbonStats, shareColor } from "../lib/ribbon.ts";
import { makeRun } from "./fixtures.ts";

test("learned share is |learned| over |known|+|learned| and bounded", () => {
  const s = learnedShare(makeRun());
  assert.deepEqual(s[0], [0, 0]);
  assert.ok(Math.abs(s[1][0] - 0.25) < 1e-12 && Math.abs(s[1][1] - 0.5) < 1e-12);
  assert.deepEqual(s[2], [0, 0]); // both forces vanish: defined as zero, not NaN
  assert.ok(s.flat().every(v => v >= 0 && v <= 1));
});

test("sign of the learned force does not matter", () => {
  const r = makeRun(); r.trajectory.forces.learned[1] = [-1, -4];
  assert.deepEqual(learnedShare(r)[1], [0.25, 0.5]);
});

test("stats find the peak and the per-edge mean", () => {
  const st = ribbonStats(learnedShare(makeRun()));
  assert.equal(st.peakShare, 0.5);
  assert.deepEqual([st.peakFrame, st.peakEdge], [1, 1]);
  assert.ok(Math.abs(st.byEdge[1] - 0.5 / 3) < 1e-12);
  assert.ok(Math.abs(st.meanShare - (0.25 + 0.5) / 6) < 1e-12);
});

test("empty input is safe and colors clamp", () => {
  assert.deepEqual(ribbonStats([]), { meanShare: 0, peakShare: 0, peakFrame: 0, peakEdge: 0, byEdge: [] });
  assert.equal(shareColor(-3), shareColor(0));
  assert.equal(shareColor(9), shareColor(1));
  assert.equal(shareColor(0), "rgb(77,212,220)");
});
