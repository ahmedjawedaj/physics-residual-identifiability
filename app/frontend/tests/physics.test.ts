import test from "node:test";
import assert from "node:assert/strict";
import { DT, agm, energies, pendulumPeriod, referenceStep, springConstants, springExact, step, type Params, type Motion } from "../lib/physics.ts";

const base: Params = { mass: 1.2, stiffness: 6, damping: 0.18, gravity: 9.81, length: 1.15, initial: 0.75 };
const run = (mode: "spring" | "pendulum", p: Params, s0: Motion, seconds: number, method: "rk4" | "symplectic") => {
  let s = s0; const n = Math.round(seconds / DT), out = [s];
  for (let i = 0; i < n; i++) { s = step(mode, p, s, DT, method); out.push(s); }
  return out;
};

test("RK4 spring matches the closed form in all three damping regimes", () => {
  const crit = 2 * Math.sqrt(base.stiffness * base.mass);
  for (const c of [0, 0.18, crit, 4]) {
    const p = { ...base, damping: c };
    const traj = run("spring", p, { q: 0.75, v: 0.3, t: 0 }, 10, "rk4");
    const worst = Math.max(...traj.map(s => Math.abs(s.q - springExact(p, 0.75, 0.3, s.t).q)));
    assert.ok(worst < 1e-7, `damping ${c}: max error ${worst}`);
  }
});

test("exact solution reproduces its own initial state and derivative", () => {
  const p = { ...base, damping: 0.4 };
  const h = 1e-6, a = springExact(p, 0.5, -0.2, h), z = springExact(p, 0.5, -0.2, 0);
  assert.equal(z.q, 0.5); assert.ok(Math.abs(z.v + 0.2) < 1e-12);
  assert.ok(Math.abs((a.q - z.q) / h - z.v) < 1e-5);
});

test("semi-implicit Euler is stable but visibly less accurate than RK4", () => {
  const p = { ...base, damping: 0 };
  const sym = run("spring", p, { q: 0.75, v: 0, t: 0 }, 20, "symplectic");
  const rk = run("spring", p, { q: 0.75, v: 0, t: 0 }, 20, "rk4");
  const err = (traj: Motion[]) => Math.max(...traj.map(s => Math.abs(s.q - springExact(p, 0.75, 0, s.t).q)));
  const e0 = energies("spring", p, sym[0]).total;
  const drift = Math.max(...sym.map(s => Math.abs(energies("spring", p, s).total - e0) / e0));
  assert.ok(drift < 0.03, `symplectic energy stays bounded, got ${drift}`);
  assert.ok(err(sym) > 100 * err(rk), `errors ${err(sym)} vs ${err(rk)}`);
});

test("undamped RK4 conserves energy and damping only removes it", () => {
  for (const mode of ["spring", "pendulum"] as const) {
    const free = { ...base, damping: 0 };
    const t1 = run(mode, free, { q: 1.1, v: 0, t: 0 }, 30, "rk4");
    const e0 = energies(mode, free, t1[0]).total;
    assert.ok(Math.max(...t1.map(s => Math.abs(energies(mode, free, s).total - e0) / e0)) < 1e-6, mode);
    const damped = { ...base, damping: 0.3 };
    const t2 = run(mode, damped, { q: 1.1, v: 0, t: 0 }, 30, "rk4");
    for (let i = 1; i < t2.length; i++) assert.ok(energies(mode, damped, t2[i]).total <= energies(mode, damped, t2[i - 1]).total + 1e-9, `${mode} gained energy at step ${i}`);
  }
});

test("pendulum: period from the AGM formula matches the simulated zero crossings", () => {
  const p = { ...base, damping: 0 };
  for (const theta0 of [0.2, 1.0, 2.4]) {
    const traj = run("pendulum", p, { q: theta0, v: 0, t: 0 }, 20, "rk4");
    const down: number[] = [];
    for (let i = 1; i < traj.length; i++) if (traj[i - 1].q > 0 && traj[i].q <= 0) down.push(traj[i - 1].t + DT * traj[i - 1].q / (traj[i - 1].q - traj[i].q));
    const measured = down[1] - down[0];
    assert.ok(Math.abs(measured - pendulumPeriod(p, theta0)) < 2e-3, `theta0 ${theta0}: ${measured} vs ${pendulumPeriod(p, theta0)}`);
  }
  assert.ok(pendulumPeriod(p, 2.4) > 1.4 * pendulumPeriod(p, 0.05), "large swings are much slower than small ones");
});

test("fine-step reference agrees with RK4 and exposes Euler's error on the pendulum", () => {
  const p = { ...base, damping: 0.05 };
  let a: Motion = { q: 1.4, v: 0, t: 0 }, b = a, c = a;
  let rkErr = 0, symErr = 0;
  for (let i = 0; i < 1200; i++) {
    a = referenceStep("pendulum", p, a); b = step("pendulum", p, b, DT, "rk4"); c = step("pendulum", p, c, DT, "symplectic");
    rkErr = Math.max(rkErr, Math.abs(a.q - b.q)); symErr = Math.max(symErr, Math.abs(a.q - c.q));
  }
  assert.ok(rkErr < 1e-6 && symErr > 1e-3, `rk ${rkErr}, symplectic ${symErr}`);
});

test("agm and spring constants", () => {
  assert.ok(Math.abs(agm(1, 1) - 1) < 1e-15);
  assert.ok(Math.abs(agm(1, Math.SQRT1_2) - 0.8472130847939792) < 1e-12);
  const c = springConstants({ ...base, damping: 2 * Math.sqrt(base.stiffness * base.mass) });
  assert.equal(c.regime, "critically damped");
  assert.ok(Math.abs(c.omega0 - Math.sqrt(5)) < 1e-12);
});
