# PhyScope v0.5 release notes: M5 runs live

Date: 24 December 2026. Scope: local application only. No model was trained or changed, and no stored result changed.

## Why

M5, the gauge-fixed hybrid, was in the study results and in the Research gauge lab, but it was missing from every screen that runs a model live.

## What was added

- **Lab.** A "Model study" choice. "Original 60" is still the default. "Gauge study" offers M2, M4 and M5 at the base setting, and M2 and M5 with the k learning rate times 10, on any of the ten data draws.
- **Runs, evidence and Reproduce.** M5 runs are sealed, indexed, verified by recomputing and exported like any other run. They carry their study, data draw and training setting.
- **Compare.** The pair maker offers only models of the same draw. A gauge run and an original run are never ranked. A base run against a times 10 run is ranked with a note that the training settings differ.
- **Monitor.** The fleet audit has a second page for the gauge study with reported k, residual slope, wrong count and forecast error per regime. The stream monitor accepts gauge models.
- **Proof and Learn.** Each regime has an M5 chapter with its own table, the findings and, in R1 and R2, the three frozen-protocol tests of M5. Learn can also run M2 and M5 live. The original tables still hold M0 to M4 only.
- **Demo script.** `scripts/gauge_tour.py` prints the same table as the app and runs M5 live.

## Why it is a separate study

The gauge models were trained on ten other data draws and for 180 iterations. The original 60 used one dataset and 160 iterations. The loss scaling differs, and M4 uses another penalty (0.01 against 0.1). Mixing them in one table would compare training budgets and data, not models. The original counts (60 models, 36 hybrids, 16 wrong, 14 flagged) are unchanged and a test holds them fixed.

## How the models were selected

All 200 saved Phase 22 models with optimiser seed 11, starting k 0.7, 200 training trajectories and 180 iterations, for M2, M4 and M5 at the base setting and M2 and M5 at the times 10 setting, over four regimes and ten draws. No model was chosen by its result. `app/scripts/build_gauge_manifest.py` writes `runs/phase22/APP_MODELS.json` only if every hash agrees with what was recorded at training time, and `--check` rebuilds it byte for byte.

## Safety

- M5 weights load into the plain M2 class without an error and give wrong forces. Every load goes through the gauge-fixed class and is checked against the stored fitted k and residual slope. A test shows the trap and the refusal.
- An edited model, data file or manifest is refused with 409. A missing manifest gives 503. In both cases the original 60 keep working.

## What the pages show (means over ten draws, 50-step test error)

| Regime (true k) | Setting | M2 k | M5 k | M5 error over M2 error |
|---|---|---|---|---|
| R0 (1.00) | base | 0.756 | 0.979 | 5.7 |
| R1 (1.00) | base | 0.759 | 0.993 | 3.8 |
| R2 (1.00) | base | 0.757 | 0.952 | 3.9 |
| R3 (1.30) | base | 0.771 | 1.093 | 13.8 |
| R0 (1.00) | k rate x10 | 0.951 | 1.000 | 0.4 |
| R1 (1.00) | k rate x10 | 0.924 | 1.000 | 0.7 |
| R2 (1.00) | k rate x10 | 1.007 | 0.998 | 0.7 |
| R3 (1.30) | k rate x10 | 1.174 | 1.299 | 2.1 |

The report gives 3.5 (R1) and 4.0 (R2) because its test averages two optimiser seeds per draw. The app uses seed 11 only. The times 10 setting was chosen after the base results were seen, so it is exploratory.

## Known limits

- The audit reads the residual slope at rest. M5 fixes that slope at zero, so the audit can never flag M5, even when its k is wrong. Of the 80 M5 models 10 report a wrong k (all in R3 at the base setting) and none is flagged. There the residual still carries about 0.19 of the missing 0.21 away from rest.
- The report says the label-free check was not tested on M5. This page now shows the result: it does not work on M5.
- One optimiser seed per draw. With five fresh seeds the times 10 ratio is 1.06 in R1 (a tie, so the 0.7 above is not a gain) and 0.66 in R2. R0 and R3 have no other seeds.
- All data are synthetic.

## Also fixed

- Comparing two runs of the same model gave duplicate chart keys.
- The Proof page said that R3 changes the stiffness of "some springs" and, when M0 was best there, that nothing was missing from the physics. R3 adds 0.3 to every spring, in the same form as the known term. Both sentences are corrected.
- One heading on Proof still said "pre-registered". It now says "frozen-protocol".
- On a phone the Lab page scrolled sideways after a run.
- `run_physcope.command` kept using an old frontend build after the source changed, so new screens did not appear. It now rebuilds when the source is newer than the build.
- The browser tab had no icon, which logged a 404 on each load.
- The stream page always said that the alarm score tracks forecast damage. It now depends on the correlation.

## Checks run on 24 December (Linux, Python 3.13, torch 2.16 CPU, Node 22, Chrome)

| Check | Before | After |
|---|---|---|
| `pytest tests` | 180 passed, 3 failed | 222 passed, 4 skipped, the same 3 failed (this repository, where the report-dependent checks are optional) |
| Frontend unit tests | 77 passed | 88 passed |
| UI test on the live API | 15 passed | 22 passed |
| Accessibility tests | 13 passed | 14 passed |
| Smoke test through the frontend proxy | not rerun | 34 passed |
| Browser UI test in Chrome (`ui_smoke.py`) | not rerun | 50 passed |
| API outage and restart test in Chrome (run before the review fixes) | not rerun | all passed, 1 skipped because it ran as root |
| Container file list, API booted from it | not rerun | 90 calls passed. No Docker image was built |

The 3 failures need raw NRI files that were not in the test copy. They are unrelated to the app.

## Reviews

Two AI reviewers worked on separate copies. They saw the version before the Proof and Learn chapters were added. This is not a human review.

- **Science.** Rebuilt 20 models from the raw weights with separate code. The largest trajectory difference was 3.7e-6. All 200 models match the selection rule. It found wrong or oversold wording, now fixed: why the audit misses M5 in R3, the M4 penalty difference, and the R1 gain that fresh seeds do not confirm.
- **Code.** No path where M5 runs as M2 or a mixed pair is ranked. It found bugs, now fixed with tests: a cached audit missed a file changed later, the pair maker could start a model no longer selected, the stream page could show one model's numbers under another's name, the page used a stricter parity limit than the server, and a badly shaped manifest broke the health check. Nine deliberate faults put into the final code were all caught by the tests.

The manifest hash is stored next to the manifest, so someone who edits both files is caught only by `build_gauge_manifest.py --check`, which a test runs.
