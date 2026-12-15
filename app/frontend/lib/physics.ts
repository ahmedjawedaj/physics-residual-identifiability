/** Numerical physics for the Studio sandbox. Pure functions, no React. These are simulations, not trained models. */
export type Mode = "spring" | "pendulum";
export type Method = "rk4" | "symplectic";
export type Params = { mass: number; stiffness: number; damping: number; gravity: number; length: number; initial: number };
export type Motion = { q: number; v: number; t: number };

/** Fixed step in seconds. */
export const DT = 1 / 120;

/** Spring: m x'' = -k x - c v.  Pendulum: m L^2 th'' = -m g L sin th - c L^2 th' (linear drag c on the bob). */
export function accel(mode: Mode, p: Params, q: number, v: number): number {
  return mode === "spring"
    ? (-p.stiffness * q - p.damping * v) / p.mass
    : -(p.gravity / p.length) * Math.sin(q) - (p.damping / p.mass) * v;
}

export function step(mode: Mode, p: Params, s: Motion, dt: number = DT, method: Method = "rk4"): Motion {
  if (method === "symplectic") {
    const v = s.v + accel(mode, p, s.q, s.v) * dt; // semi-implicit (symplectic) Euler
    return { q: s.q + v * dt, v, t: s.t + dt };
  }
  const f = (q: number, v: number) => [v, accel(mode, p, q, v)] as const;
  const [k1q, k1v] = f(s.q, s.v);
  const [k2q, k2v] = f(s.q + 0.5 * dt * k1q, s.v + 0.5 * dt * k1v);
  const [k3q, k3v] = f(s.q + 0.5 * dt * k2q, s.v + 0.5 * dt * k2v);
  const [k4q, k4v] = f(s.q + dt * k3q, s.v + dt * k3v);
  return { q: s.q + (dt / 6) * (k1q + 2 * k2q + 2 * k3q + k4q), v: s.v + (dt / 6) * (k1v + 2 * k2v + 2 * k3v + k4v), t: s.t + dt };
}

export function energies(mode: Mode, p: Params, s: Motion) {
  const kinetic = mode === "spring" ? 0.5 * p.mass * s.v * s.v : 0.5 * p.mass * p.length * p.length * s.v * s.v;
  const potential = mode === "spring" ? 0.5 * p.stiffness * s.q * s.q : p.mass * p.gravity * p.length * (1 - Math.cos(s.q));
  const force = mode === "spring"
    ? -p.stiffness * s.q - p.damping * s.v
    : -p.mass * p.gravity * p.length * Math.sin(s.q) - p.damping * p.length * p.length * s.v;
  return { kinetic, potential, total: kinetic + potential, force };
}

export function springConstants(p: Params) {
  const omega0 = Math.sqrt(p.stiffness / p.mass);
  const zeta = p.damping / (2 * Math.sqrt(p.stiffness * p.mass));
  const regime = Math.abs(zeta - 1) < 1e-9 ? "critically damped" : zeta < 1 ? (zeta === 0 ? "undamped" : "underdamped") : "overdamped";
  return { omega0, zeta, period: (2 * Math.PI) / omega0, regime };
}

/** Closed-form solution of the linear damped spring from (q0, v0) after tau seconds. */
export function springExact(p: Params, q0: number, v0: number, tau: number): { q: number; v: number } {
  const { omega0, zeta } = springConstants(p);
  const a = zeta * omega0;
  if (Math.abs(zeta - 1) < 1e-9) {
    const B = v0 + a * q0, e = Math.exp(-a * tau);
    return { q: e * (q0 + B * tau), v: e * (B - a * (q0 + B * tau)) };
  }
  if (zeta < 1) {
    const w = omega0 * Math.sqrt(1 - zeta * zeta), B = (v0 + a * q0) / w, e = Math.exp(-a * tau);
    const c = Math.cos(w * tau), s = Math.sin(w * tau);
    return { q: e * (q0 * c + B * s), v: e * (-a * (q0 * c + B * s) + (-q0 * w * s + B * w * c)) };
  }
  const b = omega0 * Math.sqrt(zeta * zeta - 1), r1 = -a + b, r2 = -a - b;
  const C1 = (v0 - r2 * q0) / (r1 - r2), C2 = q0 - C1;
  return { q: C1 * Math.exp(r1 * tau) + C2 * Math.exp(r2 * tau), v: C1 * r1 * Math.exp(r1 * tau) + C2 * r2 * Math.exp(r2 * tau) };
}

export function agm(a: number, b: number): number {
  for (let i = 0; i < 40 && Math.abs(a - b) > 1e-15 * a; i++) [a, b] = [(a + b) / 2, Math.sqrt(a * b)];
  return a;
}

/** Undamped pendulum period for amplitude theta0 (rad, below pi), exact via the arithmetic-geometric mean. */
export function pendulumPeriod(p: Params, theta0: number): number {
  return (2 * Math.PI * Math.sqrt(p.length / p.gravity)) / agm(1, Math.cos(theta0 / 2));
}

/** High-accuracy numerical reference: RK4 with `sub` times smaller steps. */
export function referenceStep(mode: Mode, p: Params, s: Motion, dt: number = DT, sub = 16): Motion {
  let r = s;
  for (let i = 0; i < sub; i++) r = step(mode, p, r, dt / sub, "rk4");
  return r;
}
