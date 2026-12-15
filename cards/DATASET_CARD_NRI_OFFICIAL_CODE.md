# Dataset card: NRI SpringSim data generated with the official code

**Source of the code.** https://github.com/ethanfetaya/NRI at commit `e63fcb0144bca60eb1cffed9a94489de928d6c23` (license file kept beside the code in `external_sources/nri_official/`).
**Important caveat.** The official data release was not downloaded and the upstream publishes no data hash. These files were generated here with the official generator. They are official-code-generated data, not the official file.

## What the data are
Five-particle 2D spring systems with random spring graphs, equal masses, 79 saved time steps, dt 0.02. Train 80, validation 20, test 20 trajectories. Split hashes are in `external_bench/official_nri/manifest.json`.

## Evaluation
Models M0 (known spring force only), M1 (learned force only) and M2 (known force plus learned graph residual), 260 updates, validation-only checkpoint selection, three optimizer seeds (2026, 11, 22), 30-step test horizon. Summary: `external_bench/official_checkpoints/OFFICIAL_RESULTS_SUMMARY.json`.

## Findings recorded in the summary
True spring coefficient is 0.1. M0 recovers it to within 3e-7. M2 fits about 0.0714 and still forecasts well, which is the same identifiability pattern as in the synthetic study. Seeds share one dataset, so the spread is optimizer variability only.

## Limits
Full states observed, graph given, graph inference not evaluated, force law fully known for M0. A local port of the simulator was checked equal to the official simulator before this run.
