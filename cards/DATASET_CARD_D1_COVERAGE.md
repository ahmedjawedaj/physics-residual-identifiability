# Dataset card: D1 synthetic coverage dataset

**What it is.** 20,000 locally generated trajectories of scalar-coordinate graph spring systems. Built to cover graph families, force laws, observation noise, horizons and parameter ranges, with frozen splits and leakage checks.
**What it is not.** Not external data, not a physical measurement, not independently reproduced. Unit masses. Scalar generalized coordinates, not 3D springs.

## Provenance
- Generator: `e2lab/coverage22.py`, protocol `runs/D1/FROZEN_PROTOCOL.json` (sha256 `997d273f81d2fc553febed1706723d735609605547e2c173212294ff70e1ef12`), seed 220000.
- Integrator: scipy DOP853 rtol 1e-10 atol 1e-12, unit masses. Time step 0.05.
- Force: edge force f = k_e*d + c*w + c3*w^3 + beta*d^3 with d = q_j - q_i and w = v_j - v_i, applied equal and opposite.
- Observation: clean state plus Gaussian noise sigma on every coordinate (positions and velocities).
- Manifest: `runs/D1/MANIFEST.json` lists the sha256 of all 960 shard files. `python -m e2lab.coverage22 verify --root .` rechecks them.

## Layout
- Public: `data/D1/<split>/cell_NNNN.npz` holds `states` (trajectories, steps, 2, nodes), `edges`, `ids`, `dt`, `sigma`. No parameters, no law name, no clean states.
- Oracle: `oracle/D1/<split>/cell_NNNN_oracle.npz` holds `clean`, `law`, `params` (k, c, c3, beta, delta_k, per-edge stiffness) and `init_hash`. Training code must not read this path.
- A cell shares one graph, one force law, one noise level and one horizon. Parameters and initial states vary per trajectory.

## Splits
{"ood_energy": 1000, "ood_force": 1500, "ood_graph": 1500, "test": 2000, "train": 12000, "val": 2000}

- train, val and test share graph families, force laws and amplitude range and differ in random draws.
- ood_graph uses graph families absent from train: grid, complete.
- ood_force uses force laws absent from train: nonlinear_damping, hetero_edges.
- ood_energy uses initial amplitudes [1.0, 1.6] against [0.2, 0.8] in train.

## Coverage by split (trajectories)
**Graph family**

| family | ood_energy | ood_force | ood_graph | test | train | val |
|---|---|---|---|---|---|---|
| chain | 200 | 300 | 0 | 400 | 2400 | 400 |
| complete | 0 | 0 | 750 | 0 | 0 | 0 |
| er | 200 | 300 | 0 | 400 | 2400 | 400 |
| grid | 0 | 0 | 750 | 0 | 0 | 0 |
| ring | 200 | 300 | 0 | 400 | 2400 | 400 |
| star | 200 | 300 | 0 | 400 | 2400 | 400 |
| tree | 200 | 300 | 0 | 400 | 2400 | 400 |

**Force law**

| law | ood_energy | ood_force | ood_graph | test | train | val |
|---|---|---|---|---|---|---|
| damped | 200 | 0 | 250 | 360 | 2000 | 360 |
| hardening | 150 | 0 | 250 | 320 | 2000 | 320 |
| hetero_edges | 0 | 750 | 0 | 0 | 0 | 0 |
| linear | 200 | 0 | 250 | 360 | 2000 | 360 |
| mixed | 150 | 0 | 250 | 320 | 2000 | 320 |
| nonlinear_damping | 0 | 750 | 0 | 0 | 0 | 0 |
| offset | 150 | 0 | 250 | 320 | 2000 | 320 |
| softening | 150 | 0 | 250 | 320 | 2000 | 320 |

**Observation noise**

| sigma | ood_energy | ood_force | ood_graph | test | train | val |
|---|---|---|---|---|---|---|
| sigma=0.0 | 250 | 400 | 400 | 520 | 3000 | 520 |
| sigma=0.003 | 250 | 400 | 400 | 520 | 3000 | 520 |
| sigma=0.01 | 250 | 350 | 350 | 480 | 3000 | 480 |
| sigma=0.03 | 250 | 350 | 350 | 480 | 3000 | 480 |

**Horizon (steps, dt 0.05)**

| steps | ood_energy | ood_force | ood_graph | test | train | val |
|---|---|---|---|---|---|---|
| steps=101 | 350 | 500 | 500 | 680 | 4000 | 680 |
| steps=201 | 350 | 500 | 500 | 680 | 4000 | 680 |
| steps=401 | 300 | 500 | 500 | 640 | 4000 | 640 |

## Checks recorded in the manifest
- Total trajectories 20000 against 20000 expected. Duplicate ids: 0.
- Initial-state hash overlap between any two splits: 0.
- OOD graph families disjoint from train: True. OOD force laws absent outside ood_force: True.
- Undamped linear laws, maximum relative energy drift: 1.95e-07. Damped laws, share of steps with non-increasing energy (minimum over trajectories): 1.0.
- Public shard files carry no parameter fields: True.
- Tests: `tests_coverage22.py` (field equals the reference field, analytic two-node frequency, determinism, split disjointness, noise level).

## Known limits
- Deterministic graph families (chain, ring, star) repeat the same structure across splits by design. Only initial states and parameters are disjoint for them.
- The `offset` law has dynamics that depend only on k plus delta_k, so k and delta_k are not separately identifiable from trajectories. This is intended.
- Noise is Gaussian, independent, and applied to positions and velocities.
- Intended use: method development and stress testing on one synthetic mechanism family. Do not read results on D1 as evidence about real systems.
