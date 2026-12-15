# Physics-residual identifiability

When a neural network corrects a known physical model, the physical constants it reports can stop meaning anything even while forecasts stay accurate. This repository studies that failure on spring-coupled graph dynamics. It contains the simulators, training and evaluation code, frozen study protocols, saved results with hashes, and a small web app for exploring the results.

## The problem

A hybrid model writes the force on each edge as a known term plus a learned residual, `F = k̂·d + g(d, w)`. If the residual is flexible enough to contain a linear term in the edge displacement `d`, the fitted constant `k̂` and the residual's slope `a(0,0)` can trade off against each other. Training loss only sees their sum `k_eff = k̂ + a(0,0)`. That sum is the gauge. The split between "known" and "learned" is then set by the starting value and the optimiser, not by the data.

## What the experiments show

All data are simulated. Results are exploratory unless a study says otherwise.

- The gauge identity is exact, and the fitted stiffness of an unconstrained hybrid follows its starting value (regression slope about 0.88 in the damped and cubic regimes).
- A gauge-fixed residual reduces that dependence (slope 0.21 in the damped regime and 0.41 in the cubic regime). At the registered budget it forecasts worse in 10 of 10 data draws, by a factor of about 3.5 to 4.
- Choosing the penalty strength on validation loss did not reliably recover the true stiffness. In the damped regime validation picked the plain hybrid in 5 of 5 seeds, with a stiffness error of about 0.26.
- A label-free check on the residual's slope at the origin flagged 39 of 44 wrong models with no false flags.
- A cheap fitted physical model matched or beat the hybrid in most settings. The hybrid did not generalise better than fitted physics.

Full write-up: `docs/PHASE22_REPORT.md`. Maths: `MATHEMATICAL_FOUNDATIONS.md`. Related work: `LITERATURE_NOVELTY_MATRIX.md`.

## Models

| Model | Description |
|---|---|
| M0 | Known physics only |
| M1 | Neural network only |
| M2 | Plain hybrid |
| M3 | Hybrid with a residual-size penalty |
| M4 | Hybrid with a per-window projection penalty (adapted from published work) |
| M5 | Gauge-fixed hybrid |

Regimes R0 to R3: correct physics, missing damping, missing cubic term, and an aligned linear error. Each has train, validation and test sets plus higher-energy, larger-graph and ring-graph transfer sets.

## Layout

```
e2lab/         simulators, models, training, evaluation, study runners
tests/         unit and integration tests
protocols/     frozen study protocols with hashes
results/       saved evaluation summaries and manifests
figures/       figures generated from the saved results
cards/         dataset and model cards
docs/          study reports, reproduction notes, Stuttgart split check
app/           FastAPI backend and Next.js front end for exploring results
physical_rig/  protocol for a measured-rig study (not run)
demo/          offline replay of saved trajectories
```

## Quick start

```bash
python -m pip install -r requirements.txt
PYTHONPATH=. pytest -q tests/test_physics.py tests/test_models.py tests/test_train.py
PYTHONPATH=. python -m e2lab.reference_proof --out results/proof
PYTHONPATH=. python -m e2lab.dataset --root . --steps 201
PYTHONPATH=. python -m e2lab.train --root . --regime R2 --variant M4 --seed 11 --iterations 160 --lambda-pen 0.1
PYTHONPATH=. python -m e2lab.evaluate --root .
```

See `docs/REPRODUCE_PHASE22.md` for the 2,960-job study and `app/README.md` for the web app.

## Data

Datasets are generated, not stored. The generator is `e2lab/dataset.py` with seed 651, and SHA-256 manifests let you check a regenerated copy. The Stuttgart coupled mass-spring-damper data (DaRUS-4768, CC BY 4.0) is an external benchmark. Download it separately and check it against the MD5 in `cards/DATASET_CARD_STUTTGART_OFFICIAL.md`. Model checkpoints and files over 3 MB are not in this repository.

## Status and limits

- Simulated data only. No measured physical rig has been run.
- Studies are labelled exploratory. Each follow-up study was frozen under a locally hashed protocol, which is not an outside pre-registration.
- The Stuttgart split mapping equals the dataset authors' own split and passes a machine check (`docs/STUTTGART_SPLIT_CONFIRMATION.md`). A human sign-off is still pending.
- Tests that read generated datasets or checkpoints need those regenerated first.

## Authors

Ahmed Jawed, Imran Saeed, Khadija.

## License

MIT. See `LICENSE`.
