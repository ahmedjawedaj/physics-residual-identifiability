# Physics-residual identifiability

When a neural network corrects a known physical model, the physical constants the model reports can stop meaning anything, even while its forecasts stay accurate. This repository studies that failure on spring-coupled graph dynamics. It contains the simulators, training and evaluation code, frozen study protocols, saved results with SHA-256 manifests, tests, and a small web app (PhyScope) for exploring the results.

All data in the main studies are simulated. Every claim below is tied to a saved result file, and results are exploratory unless a study says otherwise.

## Contents

1. [The problem](#the-problem)
2. [Key findings](#key-findings)
3. [Models and regimes](#models-and-regimes)
4. [Studies in this repository](#studies-in-this-repository)
5. [Repository layout](#repository-layout)
6. [Getting started](#getting-started)
7. [Quick start for the research code](#quick-start-for-the-research-code)
8. [Reproducing the studies](#reproducing-the-studies)
9. [Data and checkpoints](#data-and-checkpoints)
10. [Integrity and reproducibility](#integrity-and-reproducibility)
11. [Status and limits](#status-and-limits)
12. [Citation](#citation)
13. [References](#references)
14. [Authors](#authors)
15. [License](#license)

## The problem

A hybrid model writes the force on each edge of a graph as a known physical term plus a learned residual:

```
F(d, w) = k_hat * d + g(d, w)
```

where `d` is the displacement across the edge and `w` the relative velocity. If the residual `g` is flexible enough to contain a linear term in `d`, then the fitted constant `k_hat` and the residual's slope at the origin, `a(0,0)`, can trade off against each other. The training loss sees only their sum:

```
k_eff = k_hat + a(0,0)
```

That sum is the gauge. Moving stiffness between `k_hat` and the residual changes no prediction. The split between "known physics" and "learned correction" is therefore set by the starting value and by the optimiser, not by the data. A good forecast does not show that the reported physical constant is right.

The question studied here: **when does a neural residual hide the physics, and what does it cost to stop it?**

## Key findings

All numbers come from simulated six-node spring chains. See the status section for limits.

- **The gauge identity is exact.** In the aligned-linear regime two worlds with different stiffness produce identical trajectories (state difference 0.0).
- **Good forecast, wrong stiffness.** In the original three-seed study the plain hybrid reported a fitted stiffness of about 0.75 to 0.76 against a true value of 1.0. This happened even when nothing was missing from the physics (regime R0), and it still beat physics-only forecasts in the regimes with missing terms.
- **The fitted stiffness follows its starting value.** Regressing the fitted `k_hat` on the starting `k_init`, the slope is about 0.88 and 0.89 for the unconstrained hybrid in the damped and cubic regimes, and 0.78 and 0.81 for the projection-penalty model.
- **Fixing the gauge helps but costs accuracy.** The gauge-fixed model cuts the slope to 0.21 and 0.41, but at the registered training budget it forecasts worse in 10 of 10 data draws. With a ten-times stiffness learning rate its slope falls to 0.003, but that rate was chosen after seeing results, so it is exploratory, and a faster rate also pulls the plain hybrid toward 1.
- **Choosing the penalty on validation loss does not reliably recover the stiffness.** In the damped regime (R1) and cubic regime (R2) validation chose no penalty in 5 of 5 seeds at the default size, leaving a stiffness error of about 0.24 while the forecast still beat physics-only. A larger setup let validation pick a penalty that recovered the stiffness in 4 of 5 R2 seeds, while R1 stayed wrong in 5 of 5.
- **The error can be read without labels.** The residual's slope at the origin, taken from the weights, flagged 39 of 44 wrong-stiffness models with no false flags, and all 10 wrong validation-selected ones, without using the true stiffness.
- **The residual often does not earn its place.** A cheap fitted physical model matched or beat the hybrid in most settings. In the stress study 1 of 16 tests passes Holm correction.

Full write-ups: `docs/PHASE22_REPORT.md` (gauge study) and `docs/RELEASE_NOTES_v0.4.md`. Mathematics: `MATHEMATICAL_FOUNDATIONS.md`. Related work: `LITERATURE_NOVELTY_MATRIX.md`.

## Models and regimes

| Model | Description |
|---|---|
| M0 | Known physics only (fitted spring constant) |
| M1 | Neural network only (learns the whole edge force) |
| M2 | Plain hybrid: spring term plus neural residual |
| M3 | Hybrid with a residual-size penalty (in the original 60 checkpoints) |
| M4 | Hybrid with a per-window projection penalty, adapted from published work [2] |
| M5 | Gauge-fixed hybrid, removing the linear freedom of the residual in the spirit of [3] |

| Regime | What the assumed physics gets wrong |
|---|---|
| R0 | Nothing. Correct prior, linear springs only |
| R1 | Missing damping. A velocity force is omitted |
| R2 | Missing cubic term. A nonlinear force is omitted |
| R3 | Aligned linear error. An extra linear term, exactly ambiguous with the stiffness |

Setup: a chain of six unit masses, RK4 integration for training and rollout, 200 training, 40 validation and 40 test trajectories per regime, checkpoints chosen on validation loss only. Each regime also has higher-energy, larger-graph and ring-graph transfer sets.

## Studies in this repository

| Study | Size | Status |
|---|---|---|
| Original study | 60 checkpoints (R0 to R3, M0 to M4, three seeds) | exploratory |
| Phase 22 gauge study (`PHASE22_GAUGE_V1` plus amendments A1 to A3) | 2,960 jobs, 800 under a locally hashed frozen protocol | confirmatory part and exploratory amendments |
| Validation sweep `TA_VALSWEEP_V1` | 120 models | exploratory |
| Scale check `TA_SCALED_V1` | 60 models (width 64, 720 updates, 1000 trajectories) | exploratory |
| Factor ablation `TA_ABLATE_V1` | 360 models | exploratory |
| Data-draw replication `TA_DRAWS_V1` | 240 models | exploratory |
| Label-free diagnostic `TA_LABELFREE_V1` | 100 models | exploratory |

Protocols are hashed with SHA-256 on this machine before training and stored beside the results. This is a frozen protocol, not an outside pre-registration. The `ta_` prefix in file names is an internal naming convention for the follow-up studies.

## Repository layout

```
e2lab/            simulators, models, training, evaluation, study runners and analysis
tests/            unit and integration tests
protocols/        locked study protocols with SHA-256 files
results/          saved evaluation summaries, sweep outputs and run manifests
figures/          figures generated from the saved results
cards/            dataset and model cards
docs/             study reports, reproduction notes, Stuttgart split check
scripts/          analysis, figure and verification scripts
app/              PhyScope: FastAPI backend and Next.js front end
physical_rig/     protocol for a measured-rig study (not run)
demo/             offline replay of saved trajectories (Physics_Replay.html)
external_bench/   adapters and reports for external benchmarks
oracle/           reference solutions used by tests
data/             dataset splits (the large D1 set is regenerated)
```

Key modules in `e2lab/`: `physics.py` (spring dynamics), `models.py` (M0 to M4), `train.py` (training), `evaluate.py` (rollout metrics), `dataset.py` (seeded data generator), `stats.py` (cluster-aware uncertainty over independent data seeds), `phase22_gauge.py` (the gauge-fixed M5 and the gauge study), `published_projection.py` (projection penalty), and the `ta_*` sweep runners.

## Getting started

This section takes a new team member from a fresh clone to a running app and a passing test run. Every step works on CPU. No GPU, no cloud account and no API key is needed.

### What you need

| Tool | Version | Used for |
|---|---|---|
| Python | 3.10 to 3.12 | research code, tests and the API backend |
| Node.js and npm | Node 20 or newer (18.18 is the minimum for Next.js 15) | PhyScope front end |
| Git | any recent version | cloning |
| Disk space | about 1 GB free | repository (about 200 MB), Python and Node packages |

Tested on Linux and macOS. On Windows use WSL 2 with Ubuntu and follow the Linux steps. The `.command` launchers in `app/` are for macOS only.

### 1. Clone

```bash
git clone https://github.com/ahmedjawedaj/physics-residual-identifiability.git
cd physics-residual-identifiability
```

The clone includes the 60 original model checkpoints, the dataset splits and the saved run files, so the app and most tests work immediately. Only the large coverage dataset D1 is left out. It is hosted on Google Drive (see [Data and checkpoints](#data-and-checkpoints)).

### 2. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements_app.txt
```

`requirements.txt` covers the research code and tests (numpy, scipy, torch, matplotlib, pytest, reportlab). `requirements_app.txt` adds the web app backend and its tests (fastapi, uvicorn, pydantic, httpx, pandas). The default `torch` wheel works. For a smaller CPU-only install on Linux, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` first.

Set single-threaded math libraries so numbers match the stored runs, and put the repository root on the Python path:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.
```

### 3. Check the install

```bash
python -m pytest -q tests/test_physics.py tests/test_analytical.py tests/test_models.py
```

These tests need no stored data and finish in seconds. For the full backend and study suite run `python -m pytest tests -q`, which takes a few minutes. A few tests skip on purpose when an optional input is absent, and the skip reason is printed.

### 4. Run the PhyScope app

Open two terminals in the repository root, with the virtual environment active in the first.

Terminal 1, the API (port 8012):

```bash
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8012
```

Check it at `http://127.0.0.1:8012/api/health`.

Terminal 2, the front end (port 3001):

```bash
cd app/frontend
npm install
npm run dev -- --port 3001
```

Open `http://127.0.0.1:3001`. The front end proxies `/api/*` to the backend. To point it elsewhere, set `PHYSCOPE_API_URL` before starting it. Saved runs are written to `app/backend/runs`, or to the folder in `PHYSCOPE_RUNS_DIR` if you set it.

On macOS you can instead double-click `app/run_physcope.command`. It starts both services and restarts either one if it exits. Press Control-C in its window to stop. `app/run_physcope_rebuild.command` does a production build first, and `app/run_physcope_alt_ports.command` uses other ports if 8012 or 3001 is taken.

Docker is optional: `docker compose -f app/compose.yaml up --build` exposes the front end on 3001 and the API on 8011.

### 5. What the app shows

| View | Purpose |
|---|---|
| Studio | interactive spring and pendulum simulations with no learned model |
| Lab | run a stored checkpoint against the reference trajectory. Model study "Original 60" has M0 to M4. "Gauge study" has M2, M4 and M5 on ten data draws |
| Runs and Compare | saved runs side by side, with a guard that blocks unfair comparisons, including any ranking of one study against the other |
| Proof | stored results regime by regime, the tests that cover them, and an M5 chapter |
| Monitor | fleet audit of the original 60 models and, separately, of the 200 gauge models, a stream monitor and API telemetry. The audit flags a model whose residual slope at the origin is large, without using the true stiffness. It cannot flag M5, whose slope is fixed at zero |
| Research | the stored study results, a gauge lab where you move the starting stiffness and watch the fitted value follow it, and the hash checks |
| Learn | short explanations of the ideas, with M5 runs next to M2 |

The app replays stored checkpoints and hash-checked evidence. It is a viewer for the studies and does not train anything.

### 6. Front end tests

```bash
cd app/frontend
npm run lint            # TypeScript check
npm test                # unit tests, including the Monitor logic
npm run build           # production build
# with the API running on port 8012:
npm run test:ui         # UI scenarios in jsdom against the live API
npm run test:a11y       # automated axe accessibility scan
```

The jsdom tests stub the 3D scene, so they are not a real browser test. `app/MAC_BROWSER_CHECKLIST.md` lists the manual browser checks.

### 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: e2lab` | run from the repository root with `export PYTHONPATH=.` |
| `Address already in use` on 8012 or 3001 | stop the old process, or pick another port and set `PHYSCOPE_API_URL` to match |
| App shows "API offline, retrying" | the backend is not running or is on another port. The app reconnects by itself once it is up |
| Monitor or Lab shows an empty registry | you are not in the repository root, or the clone is incomplete. Check that `results/R0/M2/seed_11` exists |
| `npm install` fails on an old Node | upgrade to Node 20 and delete `app/frontend/node_modules` |
| Slightly different numbers on your machine | keep the three thread variables set to 1. Stored runs were made on Linux with CPU PyTorch |
| A test says the written report is not part of this repository | expected. Those tests skip when the paper source is absent |
| Something about D1 is missing | download it from the Google Drive link in [Data and checkpoints](#data-and-checkpoints), or generate it with `python -m e2lab.coverage22 generate` |

## Quick start for the research code

```bash
# exact reference proof of the gauge identity
python -m e2lab.reference_proof --out results/proof

# regenerate the dataset splits (seed 651) and train one model
python -m e2lab.dataset --root . --steps 201
python -m e2lab.train --root . --regime R2 --variant M4 --seed 11 --iterations 160 --lambda-pen 0.1

# evaluate
python -m e2lab.evaluate --root .
```

## Reproducing the studies

Phase 22 gauge study (rebuild the analysis files from the stored models):

```bash
python -m e2lab.phase22_analysis --root .
python -m e2lab.phase22_ext_analysis --root .
python scripts/build_gauge_lab.py .
python scripts/make_phase22_figures.py .
```

Follow-up sweeps (all resumable, run in chunks with `--max-jobs`):

```bash
python -m e2lab.ta_validation_sweep --root . --workers 4     # 120 models, about 7 minutes on 4 cores
python -m e2lab.ta_scaled_sweep --root . --workers 4         # 60 models, about 25 minutes on 4 cores
python -m e2lab.ta_ablation_sweep --root . --stage A         # 360 models, stage B only if needed
python -m e2lab.ta_draws_sweep --root . --cond default       # then --cond full, 240 models
python -m e2lab.ta_label_free --root .                       # 100 models
```

Each sweep has an analysis script in `scripts/` that writes a JSON file plus its `.sha256`, and a test in `tests/` that recomputes the headline numbers from the raw run files. Full commands are in `docs/REPRODUCE_PHASE22.md`. A reproduction from a fresh environment is described in `docs/CLEAN_COPY_REPRODUCTION_2026-12-09.md`. Retraining all 2,960 Phase 22 models is described in section 7 of `docs/PHASE22_REPORT.md`.

## Data and checkpoints

| What | Where | In the repository |
|---|---|---|
| 60 original checkpoints (R0 to R3, M0 to M4, three seeds) | `results/R*/M*/seed_*/model.pt` | yes |
| Dataset splits for the four regimes (train, validation, test and three transfer sets each) | `data/R*_*.npz` | yes (about 15 MB) |
| 200 gauge study models that the app runs live (M2, M4, M5) | listed in `runs/phase22/APP_MODELS.json` | yes |
| Phase 22 and follow-up run files and analysis outputs | `runs/`, `results/ta_*` | yes |
| External benchmark outputs and predictions | `external_bench/`, `evidence_release/` | yes |
| Coverage dataset D1 (20,000 trajectories) | `data/D1/`, `oracle/D1/` | no, about 470 MB. Download from [Google Drive](https://drive.google.com/drive/folders/1DpAE7Hljm9gz6s-5_dbT79C9KB6XDcfZ?usp=sharing) or regenerate (see below) |
| Stuttgart DaRUS-4768 raw data | download separately | no |

**Getting the D1 coverage dataset.** It is too large for GitHub, so it is hosted on Google Drive as two archives: [`data_D1.zip` and `oracle_D1.zip`](https://drive.google.com/drive/folders/1DpAE7Hljm9gz6s-5_dbT79C9KB6XDcfZ?usp=sharing) (about 232 MB each). Download both, then unzip them from the repository root so that the folders `data/D1/` and `oracle/D1/` appear:

```bash
unzip data_D1.zip
unzip oracle_D1.zip
shasum -a 256 data_D1.zip oracle_D1.zip     # Linux: sha256sum
# f25579cf3916f809e0f072802ab53be380191e90f5b184e85982793d687255ac  data_D1.zip
# 610b4614252c97835c07db5003cca4bfa84e8bbfe2a2c33d88c26c0123ef3eed  oracle_D1.zip
```

Models must never read `oracle/D1/`, which holds the clean states and true parameters. The per-shard hashes are in `runs/D1/MANIFEST.json`. To rebuild the dataset from the frozen protocol instead of downloading it, run `python -m e2lab.coverage22 generate` followed by `python -m e2lab.coverage22 verify`.

SHA-256 manifests let you check regenerated or downloaded data against the stored hashes. The generator is seeded (seed 651), so regenerating the splits reproduces them.

The Stuttgart coupled mass-spring-damper data (DaRUS-4768, CC BY 4.0, [4]) is used as an external benchmark. Download it from DaRUS and check it against the MD5 recorded in `cards/DATASET_CARD_STUTTGART_OFFICIAL.md`. `scripts/verify_stuttgart_split.py` checks that our split mapping equals the dataset authors' own splits. Dataset and model cards are in `cards/`.

## Integrity and reproducibility

- Each follow-up study has a `PROTOCOL.json` hashed before training, stored with its results.
- Analysis outputs ship with `.sha256` files, and tests recompute headline numbers from raw run files.
- `EVIDENCE_MANIFEST.json` lists stored evidence files and their hashes, and the web app verifies them before showing a run.
- Exact sign-flip tests are used for paired comparisons over data draws. With ten draws the smallest possible p-value is 0.00195.
- Stored runs were made on Linux with CPU PyTorch. A reproduction on a second, different machine has not been done yet.

## Status and limits

- Simulated data only. No measured physical rig has been run. The rig protocol is in `physical_rig/`.
- One family of scalar springs on graphs, ten data draws per study, inference conditional on the seeds used.
- Studies are labelled exploratory unless stated. Follow-up studies were frozen under a locally hashed protocol, which is not an outside pre-registration.
- The Stuttgart split mapping equals the dataset authors' own split and passes a machine check twice (`docs/STUTTGART_SPLIT_CONFIRMATION.md`). All three project members confirmed the benchmark and split mapping on 22 December 2026. This is team sign-off, not independent external reproduction.
- Assistant reviews of the code and results are not independent scientific review.
- Optional extensions such as reinforcement-learning environments were not built.

## Citation

If you use this code or the findings, please cite the repository:

```bibtex
@software{physics_residual_identifiability_2026,
  author = {Jawed, Ahmed and Saeed, Imran and Khadija},
  title  = {Physics-residual identifiability: when does a neural residual hide the physics?},
  year   = {2026},
  url    = {https://github.com/ahmedjawedaj/physics-residual-identifiability}
}
```

## References

1. C. Rackauckas et al., "Universal Differential Equations for Scientific Machine Learning," arXiv:2001.04385, 2020.
2. B. M. Györök et al., "Orthogonal projection-based regularization for efficient model augmentation," L4DC, PMLR 283:166-178, 2025.
3. B. M. Györök et al., "Orthogonal-by-construction augmentation of physics-based input-output models," IFAC J. Syst. Control 35, 100376, 2026.
4. D. Frank, "Coupled mass-spring-damper system for nonlinear system identification," DaRUS data set, 2025, doi:10.18419/DARUS-4768 (CC BY 4.0).

## Authors

Ahmed Jawed, Imran Saeed and Khadija Binte Saeed.

## License

MIT. See [LICENSE](LICENSE).
