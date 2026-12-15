#!/usr/bin/env python3
"""Executable SCIENTIFIC SANITY CHECKS  (NOT neural-model results).

Exact documented system from E2 proposal: undirected scalar-coordinate springs,
unit masses, k*d + c*w + beta*d**3, and R3 an aligned delta_k*d.
The check produces real, machine-readable outputs. Requires NumPy and SciPy.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp, simpson

N = 6
EDGES = np.asarray([(i, i + 1) for i in range(N - 1)], dtype=int)
T = np.linspace(0, 10, 201)


def vector_field(t, y, k=1.0, c=0.0, beta=0.0, delta_k=0.0):
    q, v = y[:N], y[N:]
    d = q[EDGES[:, 1]] - q[EDGES[:, 0]]
    w = v[EDGES[:, 1]] - v[EDGES[:, 0]]
    force = (k + delta_k) * d + c * w + beta * d**3
    a = np.zeros(N, dtype=np.float64)
    np.add.at(a, EDGES[:, 0], force)
    np.add.at(a, EDGES[:, 1], -force)
    return np.concatenate([v, a])


def initial_state():
    rng = np.random.default_rng(651)
    q = rng.uniform(-0.55, 0.55, N)
    v = rng.uniform(-0.2, 0.2, N)
    q -= q.mean()
    v -= v.mean()
    return np.concatenate([q, v])


def simulate(y0, **params):
    solution = solve_ivp(
        lambda t, y: vector_field(t, y, **params),
        (float(T[0]), float(T[-1])), y0, t_eval=T,
        method='DOP853', rtol=1e-11, atol=1e-13,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.T.reshape(len(T), 2, N)


def laplacian():
    L = np.zeros((N, N), dtype=float)
    for i, j in EDGES:
        L[i, i] += 1.0; L[j, j] += 1.0
        L[i, j] -= 1.0; L[j, i] -= 1.0
    return L


def exact_linear_solution(y0, stiffness=1.0):
    """Independent closed-form solution via eigendecomposition of graph Laplacian."""
    eigval, eigvec = np.linalg.eigh(laplacian())
    omega = np.sqrt(np.maximum(eigval, 0.0) * stiffness)
    q0 = eigvec.T @ y0[:N]
    v0 = eigvec.T @ y0[N:]
    qq = np.empty((len(T), N))
    vv = np.empty((len(T), N))
    for idx, w in enumerate(omega):
        if w < 1e-7:
            qq[:, idx] = q0[idx] + T * v0[idx]
            vv[:, idx] = v0[idx]
        else:
            qq[:, idx] = q0[idx] * np.cos(w*T) + v0[idx] * np.sin(w*T) / w
            vv[:, idx] = -q0[idx] * w * np.sin(w*T) + v0[idx] * np.cos(w*T)
    return np.stack([qq @ eigvec.T, vv @ eigvec.T], axis=1)


def energy(traj, k, beta=0, delta_k=0, c=0):
    q, v = traj[:, 0, :], traj[:, 1, :]
    d = q[:, EDGES[:, 1]] - q[:, EDGES[:, 0]]
    return (0.5*(v*v).sum(axis=-1)
            + 0.5*(k + delta_k)*(d*d).sum(axis=-1)
            + 0.25*beta*(d**4).sum(axis=-1))


def checks(out: Path):
    y0 = initial_state()
    config = {
        'R0': dict(k=1.0),
        'R1': dict(k=1.0, c=0.15),
        'R2': dict(k=1.0, beta=0.25),
        'R3_A': dict(k=1.0, delta_k=0.30),
        'R3_B': dict(k=1.30, delta_k=0.0),
    }
    trajectories = {name: simulate(y0, **params) for name, params in config.items()}
    r0, r1, r2, r3a, r3b = [trajectories[x] for x in config]
    E0, E1, E2 = [energy(trajectories[x], **config[x]) for x in ('R0','R1','R2')]
    report = {
        'status': 'numerical proof-of-concept executed',
        'warning': 'This validates equations, algebra, and SciPy integration only. No ML model or independent physics engine has been run.',
        'n_nodes': N, 'n_edges': len(EDGES), 'n_timesteps': len(T),
        'R0_analytic_closed_form_max_abs_state_error': float(np.max(np.abs(r0 - exact_linear_solution(y0)))),
        'R0_max_absolute_energy_drift': float(np.max(np.abs(E0 - E0[0]))),
        'R2_max_absolute_energy_drift': float(np.max(np.abs(E2 - E2[0]))),
        'R1_total_energy_change': float(E1[-1] - E1[0]),
        'R1_max_adjacent_energy_increase': float(np.max(np.diff(E1))),
        'R3_paired_world_max_abs_state_difference': float(np.max(np.abs(r3a - r3b))),
        'all_regimes_max_abs_com_position': float(max(np.max(np.abs(t[:,0,:].mean(axis=-1))) for t in trajectories.values())),
        'all_regimes_max_abs_momentum': float(max(np.max(np.abs(t[:,1,:].sum(axis=-1))) for t in trajectories.values())),
    }
    q2=r2[:, 0, :]
    d=q2[:, EDGES[:,1]]-q2[:, EDGES[:,0]]
    f=1.0*d+0.25*d**3
    k_fit=float(np.sum(d*f)/np.sum(d*d))
    k_formula=float(1.0+0.25*np.mean(d**4)/np.mean(d**2))
    report['R2_oracle_force_LS_stiffness'] = k_fit
    report['R2_analytic_projection_stiffness'] = k_formula
    report['R2_projection_formula_abs_error'] = abs(k_fit-k_formula)
    report['R2_projection_stiffness_bias'] = k_fit-1.0
    d1=r1[:,0,EDGES[:,1]]-r1[:,0,EDGES[:,0]]
    w1=r1[:,1,EDGES[:,1]]-r1[:,1,EDGES[:,0]]
    integral=simpson(d1*w1, x=T, axis=0)
    endpoint=.5*(d1[-1]**2-d1[0]**2)
    report['R1_damping_endpoint_identity_max_error'] = float(np.max(np.abs(integral-endpoint)))
    # Explicit, predeclared machine checks; tolerances refer to THIS tiny configuration only.
    assertions = {
        'R0_analytic_agreement': report['R0_analytic_closed_form_max_abs_state_error'] < 1e-8,
        'R0_energy_conservation': report['R0_max_absolute_energy_drift'] < 1e-8,
        'R2_energy_conservation': report['R2_max_absolute_energy_drift'] < 1e-8,
        'R1_energy_dissipation': report['R1_total_energy_change'] < 0 and report['R1_max_adjacent_energy_increase'] < 1e-9,
        'R3_equivalent_worlds': report['R3_paired_world_max_abs_state_difference'] < 1e-12,
        'center_of_mass': report['all_regimes_max_abs_com_position'] < 1e-9,
        'momentum': report['all_regimes_max_abs_momentum'] < 1e-9,
        'R2_projection_analytic': report['R2_projection_formula_abs_error'] < 1e-12,
        'R1_integration_identity': report['R1_damping_endpoint_identity_max_error'] < 1e-6,
    }
    report['checks'] = assertions
    report['passed'] = all(assertions.values())
    out.mkdir(parents=True, exist_ok=True)
    (out/'proof_report.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(out/'reference_trajectories.npz', times=T, edges=EDGES, **{key: value for key,value in trajectories.items()})
    return report

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('proof_outputs'))
    args=ap.parse_args()
    result=checks(args.out)
    print(json.dumps(result, indent=2))
    if not result['passed']:
        raise SystemExit('VALIDATION FAILED')
