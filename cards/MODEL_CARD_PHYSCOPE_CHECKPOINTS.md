# Model card: PhyScope spring-graph checkpoints (R0 to R3, M0 to M4)

Date written: 2026-12-08. Status: research artifact, not a product model.

## What these models are

Sixty small PyTorch checkpoints, one for each of four physical regimes (R0, R1, R2, R3), five model variants (M0 to M4) and three optimizer seeds (11, 22, 33). Each predicts the motion of a six-node spring graph by integrating a learned force law with a fixed-step differentiable RK4 solver. The files live in `results/<regime>/<variant>/seed_<seed>/model.pt` and are pinned by SHA-256 in `results/run_manifest.json`.

| Variant | Spring term | Learned residual | Extra loss term | Parameters |
|---|---|---|---|---|
| M0 | known linear spring, stiffness fitted | none | none | 1 |
| M1 | none | edge network, 16 hidden units | none | 354 |
| M2 | known linear spring, stiffness fitted | edge network | none | 355 |
| M3 | as M2 | as M2 | penalty on residual magnitude | 355 |
| M4 | as M2 | as M2 | penalty on the residual's projection onto the spring displacement | 355 |

The residual is odd in the edge displacement, so swapping the two ends of an edge flips the force. Its last layer starts at zero.

## Intended use

Inspecting how a known-physics term and a learned residual share an explanation in a controlled synthetic setting. PhyScope runs these checkpoints on stored held-out trajectories, checks the checkpoint and dataset hashes against frozen manifests and seals each run.

## Not intended for

Predicting real mechanical systems, identifying physical constants, or any safety decision. The generators are local synthetic systems. No physical rig data is used.

## Data

Locally generated trajectories from `e2lab.physics`. The four regimes add one mismatch each to a unit-stiffness linear spring: R0 none, R1 damping c = 0.15, R2 cubic stiffening beta = 0.25, R3 a stiffness shift of 0.3 on some springs. Held-out splits are the standard test split and three shifted splits (higher energy, different size, different topology). The frozen matrix uses 40 test trajectories per regime.

## Training

Adam, learning rate 0.012, fixed configuration, selection by validation error. The penalty weight for M3 and M4 is 0.01 in the training function. The fixed-configuration matrix is labelled exploratory in `results/aggregates.json`. A matched-budget study with tuned learning rates and ten independent data draws is documented separately in `runs/phase21/analysis/PHASE21_REPORT.md`.

## Results at a glance

Position RMSE after 50 rollout steps on the standard test split, mean over three seeds (from `results/aggregates.json`, lower is better).

| Regime | M0 | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| R0 | 0.000045 | 0.003141 | 0.000742 | 0.000448 | 0.000407 |
| R1 | 0.11352 | 0.001778 | 0.000511 | 0.012071 | 0.058981 |
| R2 | 0.017944 | 0.004413 | 0.002015 | 0.003204 | 0.008266 |
| R3 | 0.000270 | 0.003328 | 0.001376 | 0.006317 | 0.000641 |

Reading it: where the known spring is complete (R0) the known-only model M0 is best, and extra capacity costs accuracy. Where it omits something (R1, R2) the residual models win by a wide margin. In R3 the known-only model is competitive because the stiffness shift is mostly absorbed by a fitted k.

## Known limits

- Fitted stiffness is a decomposition coefficient, not an identified physical constant. In R3 two different splits between the known and learned terms give the same trajectories.
- Three seeds per cell. Seed spread is reported in `results/aggregates.json` and is not a confidence interval.
- Results depend on training budget. The matched-budget study shows large budget effects for M4 in R2.
- One mechanism family. Nothing here transfers to real hardware without new evidence.
- The checkpoints run on CPU in float32. Trajectories agree between machines to about 1e-6, not bit for bit.

## Reproduce

Each PhyScope run record carries a `reproduce` block with the exact request. The same request must return the same checkpoint and dataset hashes and trajectories within 1e-6. `GET /api/runs/{id}/verify` recomputes the seal and trajectory on the server.
