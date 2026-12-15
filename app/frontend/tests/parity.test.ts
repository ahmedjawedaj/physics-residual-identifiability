import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DT, step, type Motion, type Params } from "../lib/physics.ts";

// Reference solutions come from scipy DOP853 (rtol 1e-12) via app/scripts/make_golden_fixtures.py.
const gold = JSON.parse(readFileSync(new URL("../../../tests/fixtures/ts_parity_golden.json", import.meta.url), "utf8"));

test("fixture step equals the browser time step", () => assert.ok(Math.abs(gold.dt - DT) < 1e-15));

gold.cases.forEach((c: any, i: number) => {
  test(`TypeScript RK4 matches the Python reference, case ${i} (${c.mode}, damping ${c.params.damping.toFixed(3)})`, () => {
    const p: Params = { ...c.params, initial: c.q0 };
    let s: Motion = { q: c.q0, v: c.v0, t: 0 };
    let worst = 0;
    for (let n = 0; n <= Math.max(...c.samples); n++) {
      const k = c.samples.indexOf(n);
      if (k >= 0) worst = Math.max(worst, Math.abs(s.q - c.q[k]), Math.abs(s.v - c.v[k]));
      s = step(c.mode, p, s, DT, "rk4");
    }
    assert.ok(worst < gold.tolerance, `worst difference ${worst}`);
  });
});
