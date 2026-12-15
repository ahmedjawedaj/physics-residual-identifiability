# Phase 22: gauge freedom study

`PHASE22_REPORT.md` holds the study (confirmatory protocol PHASE22_GAUGE_V1 plus exploratory amendments A1 to A3). To rebuild the analysis files from the stored models and to view them in the app:

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m e2lab.phase22_analysis --root .
python -m e2lab.phase22_ext_analysis --root .
python scripts/build_gauge_lab.py .
python scripts/make_phase22_figures.py .
```

The Research view in PhyScope has a Gauge lab that reads `/api/research/phase22` and `/api/research/phase22/lab` and checks the stored hashes first. Retraining all 2960 models is described in section 7 of the report. Everything is synthetic and nothing is claimed as official, measured or independently reproduced.

## Validation-selection study (10 December 2026, exploratory)

Fresh-seed sweep with penalties chosen on validation loss. Protocol TA_VALSWEEP_V1 is hashed in `results/ta_validation_sweep/PROTOCOL.json` before any training. It trains 120 models (4 regimes, seeds 41 to 45, M0 plus M4 at penalties 0, 0.001, 0.01, 0.1 and 1).

```
python -m e2lab.ta_validation_sweep --root . --workers 4      # about 7 minutes on 4 cores, resumable
python scripts/ta_feedback_analysis.py .                      # writes runs/phase22/analysis/TA_FEEDBACK_ANALYSIS.json (+ .sha256) and figures/phase22/fig7_...png
python -m pytest tests/test_ta_feedback.py -q                 # recomputes the selection from raw run files and checks the report numbers
```

Factor ablation (TA_ABLATE_V1, 360 models) and data-draw replication (TA_DRAWS_V1, 240 models). Both are exploratory, with protocols hashed in their `PROTOCOL.json`.

```
python -m e2lab.ta_ablation_sweep --root . --stage A --max-jobs 40   # stage B (pairs) only runs if no single factor gives R2 wrong in at most 1 of 5 seeds
python scripts/ta_ablation_analysis.py .                              # writes results/ta_ablation_sweep/ABLATION_ANALYSIS.json (+ .sha256)
python -m e2lab.ta_draws_sweep --root . --cond default --max-jobs 60  # then --cond full
python scripts/ta_draws_analysis.py .                                 # writes results/ta_draws_sweep/DRAWS_ANALYSIS.json (+ .sha256)
python -m pytest tests/test_ta_ablation_draws.py -q                   # recomputes selection from raw run files and checks the report numbers
```

Label-free diagnostic (TA_LABELFREE_V1, 100 models retrained from the TA_VALSWEEP_V1 settings, exploratory).

```
python -m e2lab.ta_label_free --root . --max-jobs 60                  # resumable, run until it prints runs 100 of 100
python scripts/ta_label_free_analysis.py .                            # writes results/ta_label_free/LABEL_FREE_ANALYSIS.json (+ .sha256)
python -m pytest tests/test_ta_label_free.py -q
```

Scale check on R1 and R2 (protocol TA_SCALED_V1, hashed in `results/ta_scaled_sweep/PROTOCOL.json`): width 64, 720 updates, 1000 training trajectories (the first 200 are the original set), 60 models.

```
python -m e2lab.ta_scaled_sweep --root . --workers 4          # about 25 minutes on 4 cores, resumable, run in chunks with --max-jobs
python scripts/ta_feedback_analysis.py .                      # adds part_d_scaled_check_r1_r2 to the analysis JSON
python -m pytest tests/test_ta_feedback.py -q                 # 8 tests, includes the scaled check
```
