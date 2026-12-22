# Dataset card: Stuttgart coupled mass-spring-damper (official archive)

**Source.** DaRUS record doi:10.18419/DARUS-4768, "Coupled mass-spring-damper system" archive. File downloaded with a resumable verified downloader. MD5 `04949dfadc2bd01a404223ca93e7d789` matches the published checksum.
**Local copy.** `external_sources/stuttgart_official/` (ZIP, `archive_inventory.json`, `split_plan.json`, `imported/`).

## What the data are
Scalar input u and noisy scalar output y series from a coupled mass-spring-damper rig simulation. There are no clean states, no true parameters and no graph labels. Only the observed noisy output can be scored.

## Splits used (the dataset authors' own folders)
- In-distribution `processed/train`, `processed/validation` and `processed/test`: 120, 20 and 60 trajectories.
- Shifted-input `processed/test` of ten groups, 50 trajectories each (`ood_group_01` to `ood_group_10`).
- Counts match the published description. Sets are disjoint. `__MACOSX` and AppleDouble entries were skipped. Raw CSV files were ignored.
- **Review status.** The split mapping passed automated checks and was confirmed by all three project members on 22 December 2026, as reported by Ahmed Jawed. This is team review, not independent external validation.

## Evaluation protocol
Multi-window rolling prediction, 8 windows, horizon 20 steps, observed-output RMSE only. Checkpoints were preselected on train and validation, with no search on test or OOD. Three optimizer seeds (11, 22, 33) on one fixed data release, so the spread is optimizer variability only. Results: `external_sources/stuttgart_official/OFFICIAL_RESULTS_SUMMARY.json`.

## Results in one line each (mean over three seeds, observed RMSE)
Read from the summary file. In-distribution ranking: hybrid, neural, linear, persistence, physics. Shifted-input macro ranking: neural, hybrid, linear, persistence, physics. The physics term is a hypothesised coupled mass-spring-damper form and is misspecified for this system.

## Limits
- One data release, scalar input-output series, no parameter-recovery claim possible.
- Local code patches were needed to run the official pipeline: `is_apple_metadata` filter in `stage7_archive_discovery.py` and `--allow-legacy` and `--source-zip` arguments in `stuttgart_official_eval.py`. No data file was altered.
