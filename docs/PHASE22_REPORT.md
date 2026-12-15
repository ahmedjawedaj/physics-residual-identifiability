# Phase 22: does a neural residual hide the physics? Gauge freedom, gauge fixing, data and noise

Scope: synthetic scalar-coordinate spring graph, Phase 21 draws 301000 to 301009, generated locally. Nothing here is external, measured, official or independently reproduced.

This version replaces an earlier draft that was written before an adversarial review of the exploratory arms by a second language model. That review is not independent human review. It found overclaims, and a second pass found further omissions. Both sets are corrected below. Section 6 lists what changed.

## Status of each part

| Part | Jobs | Status |
|---|---|---|
| Base protocol PHASE22_GAUGE_V1 (families FB, FC, FE, FD, 26 tests) | 800 trained and evaluated, plus 240 Phase 21 models re-used for FD | Confirmatory for Phase 22 data only. Protocol hash frozen before any run. |
| Amendment A1, arms G, H, N | 760 | Exploratory. Written after base results were seen. |
| Amendment A2, arms K, S | 200 new | Exploratory. Written after A1 results were seen. |
| Amendment A3, arms L, P, Z, F | 1200 new | Exploratory. Written after A2 results and the review were seen. |

Total trained and evaluated in Phase 22: 2960 jobs. Primary result file hash: `runs/phase22/analysis/ANALYSIS.sha256`. Extension file: `ANALYSIS_EXT.sha256`. Per-run diagnostics: `GAUGE_LAB.json` and its hash file. The extension code never writes to the primary file. Rows in the extension carry the word "rejected" only as a label of p_holm below 0.05 inside their own arm. They are not confirmatory claims. The extension holds 130 exploratory tests and 56 of them fall below 0.05 after Holm inside their arm.

## 1. The identity behind the result

The edge residual outputs `d*a(d^2,w^2) + w*b(d^2,w^2)`. Its linear slope at zero, a(0,0), adds to the known spring constant. The loss sees `k_eff = k + a(0,0)`. Moving c from the residual into k leaves every prediction unchanged. So the data fix k_eff, and the fitted k of a spring plus residual model is set by its starting value together with the relative step sizes of k and the residual.

M5 uses the residual `d*(a - a(0,0)) + w*b`. This zeroes the tangent slope at d = 0, w = 0 only. The tangent stiffness at the origin therefore belongs to k. The residual can still carry stiffness away from the origin, so M5 does not remove all hidden stiffness. Two indices make this visible:

| Setting | Model | Origin index | Data-weighted index | Fitted k |
|---|---|---|---|---|
| Base, k_init 0.3, R1 | M2 | 0.664 | 0.648 | 0.336 |
| Base, k_init 0.3, R1 | M5 | 0.001 | 0.144 | 0.768 |
| Base, k_init 0.3, R2 | M2 | 0.655 | 0.686 | 0.338 |
| Base, k_init 0.3, R2 | M5 | 0.003 | 0.488 | 0.537 |
| Tuned, k_init 0.3, R1 | M5 | 0.000 | -0.044 | 0.996 |
| Tuned, k_init 0.3, R2 | M5 | 0.000 | 0.079 | 0.991 |

The origin index reads about zero for M5 by construction, so it cannot be used to claim M5 is clean. The data-weighted index projects the residual onto the displacements in the test data. At the base budget with a low starting k, M5 still holds a large share of the stiffness in its residual, for example 0.488 in R2. M5's k is the total tangent stiffness at the origin. In the R3 control (section 3.5) that is 1.30, not the nominal 1.0.

The k parameter is named `log_k` but is an inverse softplus. Its derivative with respect to the raw parameter is 0.26 at k = 0.3 and 0.78 at k = 1.5. This explains why the drift is asymmetric and why a low starting k moves slowly.

## 2. Confirmatory results (base protocol, Holm inside each family)

Fitted k against k_init, 180 iterations, base optimiser, mean over 10 draws (truth 1.0):

| k_init | M2 R1 | M4 R1 | M5 R1 | M2 R2 | M4 R2 | M5 R2 |
|---|---|---|---|---|---|---|
| 0.3 | 0.336 | 0.366 | 0.768 | 0.338 | 0.367 | 0.537 |
| 0.7 | 0.759 | 0.819 | 0.993 | 0.757 | 0.804 | 0.952 |
| 1.0 | 0.993 | 0.986 | 1.000 | 1.036 | 1.047 | 0.999 |
| 1.5 | 1.401 | 1.330 | 1.041 | 1.405 | 1.345 | 1.067 |

- FB: the slope of fitted k on k_init is 0.88 and 0.89 for M2 and 0.78 and 0.81 for M4 (R1, R2). It is 0.21 and 0.41 for M5. All six tests reject zero slope. One pre-registered expectation failed: M5 slopes were expected to be near zero at the base budget, and they are not. M5 reduces the dependence but does not remove it.
- FE: M5 has lower k error than M2 in 10 of 10 draws in both regimes (difference -0.24 and -0.20). This largely restates FB. At the registered budget M5 forecasts worse than M2 in 10 of 10 draws (log RMSE at step 50 higher by 1.25 and 1.39). This is the standing confirmatory finding. Section 3.1 asks whether it survives a better optimiser.
- FC: M2 beats the physics-only M0 by about 5.1 log units in R1 and 2.5 in R2, in 10 of 10 draws at n = 10 and n = 200. All methods are flat in n from 10 to 200, so the data axis never bound. An earlier phrase calling the known physics term the dominant data-efficiency lever is withdrawn, because data efficiency was never stressed in this range.
- FD: on 240 Phase 21 models, zeroing the residual (scale 0) raises RMSE by a factor of roughly 100 to 760 (geometric mean over draws) in R1 and R2 for M2, M3 and P25. M4 in R2 is the exception (0.036 against 0.13). The truth-free hidden stiffness index correlates with the log knockout ratio at Spearman rho 0.565 (exploratory, 240 models). The knockout ratio is confounded: a model whose residual carries most of the linear stiffness will break when the residual is removed regardless of how well it is identified, so FD does not by itself show that physics was lost.

If all 26 confirmatory tests were pooled into a single Holm family, the smallest adjusted p would be 0.0508. Results pass only because the protocol pre-registered four families. Each cell uses one optimiser seed per draw, except FE, which averages seeds 11 and 22. Every inference here is conditional on the seeds used. The base-protocol comparisons FE, arm G, arm S and arm F all use k_init 0.7, so the k error gap in FE depends on that choice.

## 3. Exploratory follow-ups

All of section 3 was designed after seeing earlier results. None of it is a confirmatory claim.

### 3.1 Is the M5 forecast gap an optimisation limit? (arm G)

Mean RMSE at step 50 and mean absolute k error, 10 draws:

| Setting | R1 M2 RMSE | R1 M5 RMSE | R1 M5 k error | R2 M2 RMSE | R2 M5 RMSE | R2 M5 k error |
|---|---|---|---|---|---|---|
| 180 it, k lr x1 (base) | 3.3e-4 | 1.28e-3 | 0.0070 | 1.49e-3 | 5.6e-3 | 0.048 |
| 720 it, k lr x1 | 1.6e-4 | 3.3e-4 | 0.0014 | 7.7e-4 | 1.2e-3 | 0.0063 |
| 180 it, k lr x10 | 3.3e-4 | 2.3e-4 | 0.0003 | 1.07e-3 | 7.0e-4 | 0.0027 |
| 720 it, k lr x10 | 1.4e-4 | 8.8e-5 | 0.0002 | 4.9e-4 | 3.2e-4 | 0.0011 |

Four times more iterations at the base k rate narrows the gap but M5 stays above M2 (about 2.1 times in R1 and 1.5 times in R2). A k learning rate multiplier of 10 closes the gap on seed 11. So the base forecast penalty is consistent with an optimisation limit, with one multiplier chosen after seeing base results. It is not shown to be only an optimisation artefact. Several k_init cells in later arms still show M5 worse (section 3.2).

### 3.2 Does a faster k identify k by itself? (arm K)

At 180 iterations and a k rate multiplier of 10, the slope of fitted k on k_init is 0.344 (R1) and 0.318 (R2) for M2, and 0.0033 and 0.0066 for M5. The bootstrap intervals are 0.0023 to 0.0045 and 0.0052 to 0.0080 for M5. M2 means at k_init 0.3 are 0.66 and 0.70, and at 1.5 they are 1.09 and 1.10. M5 means sit between 0.991 and 1.000 for all four starting values. The forecast differences below come from optimiser seed 11 alone. Section 3.6 shows that the between-seed sd of the M5 minus M2 difference is 0.42 to 0.80 in R1, which is as large as most of these differences, so read them as descriptive.

M5 minus M2 log RMSE at step 50 on the test split, by starting k:

| k_init | R1 | R2 |
|---|---|---|
| 0.3 | +0.38 (M5 worse, 2 of 10 draws lower, p_holm 0.23) | +0.02 (3 of 10) |
| 0.7 | -0.41 (10 of 10) | -0.29 (7 of 10) |
| 1.0 | -0.26 (9 of 10) | -0.26 (9 of 10) |
| 1.5 | -0.25 (8 of 10, p_holm 0.37) | -0.53 (9 of 10, p_holm 0.035) |

M5 is worse or tied at the lowest starting k, where the raw parameter moves slowest. Arm K reuses the k_init 0.7 jobs that were already trained in arm G.

### 3.3 Dose response of the k rate (arm L)

Slope of fitted k on k_init, mean over 10 draws, by k learning rate multiplier. Zero means fitted k ignores the start.

| Multiplier | R1 M2 | R1 M5 | R2 M2 | R2 M5 |
|---|---|---|---|---|
| x1 | 0.878 | 0.209 | 0.887 | 0.413 |
| x3 | 0.677 | 0.016 | 0.687 | 0.051 |
| x10 | 0.344 | 0.003 | 0.318 | 0.007 |
| x30 | 0.107 | 0.001 | 0.119 | 0.003 |
| x100 | 0.185 | 0.000 | 0.045 | 0.002 |

A fast k also pulls M2 toward k near 1. At x30 the R1 slope for M2 falls to 0.107. The pull is not monotone at x100, where the R1 slope rises to 0.185 and the R2 mean fitted k at k_init 1.0 is 0.783. So part of the identification seen at a tuned optimiser comes from optimiser dynamics and not from the model structure. What separates M5 is that its slope stays near zero for every multiplier of 10 or more. Its k_eff error is 0.0007 to 0.0013 in R1 and 0.0028 to 0.0038 in R2 over those multipliers. At k_init 0.7 and the base rate the M2 mean k error is 0.24.

### 3.4 Penalty sweep for M4 (arm P)

| Penalty | R1 slope | R1 log RMSE | R2 slope | R2 log RMSE |
|---|---|---|---|---|
| 0.01 | 0.78 | -6.99 | 0.81 | -6.36 |
| 0.1 | 0.26 | -5.71 | 0.25 | -5.85 |
| 1 | 0.063 | -4.29 | 0.032 | -4.74 |

The earlier statement that a plain residual penalty does not fix identification holds only for the small penalty used in the base protocol. A large penalty identifies k (slope 0.03 to 0.06) but costs about 2.7 log units of forecast error in R1 (-4.3 against -7.0). Identification and forecast quality trade off for M4. M4 was never run at a faster k rate, so this compares M4 at the base rate with M5 at the tuned rate, and it does not show that M4 would fail with a tuned k.

### 3.5 Controls R0 and R3 (arm Z)

R0 has true total linear stiffness 1.0 with no residual dynamics. R3 has true total tangent stiffness 1.3.

| Control | Model | Mean k_eff by k_init (0.3, 0.7, 1.0, 1.5) | Mean fitted k by k_init |
|---|---|---|---|
| R0 | M2 | 0.996, 1.000, 0.999, 1.000 | 0.689, 0.951, 0.975, 1.048 |
| R0 | M5 | 0.994, 1.000, 1.000, 1.000 | 0.994, 1.000, 1.000, 1.000 |
| R3 | M2 | 1.290, 1.299, 1.301, 1.298 | 0.771, 1.174, 1.289, 1.250 |
| R3 | M5 | 1.287, 1.299, 1.301, 1.300 | 1.287, 1.299, 1.301, 1.300 |

In R3 both models settle on k_eff of about 1.30, the total tangent stiffness. M5's fitted k equals that total. It is correct to call this the stiffness the data identify, and it differs from the nominal spring constant 1.0 by design. Forecast comparisons are mixed across starting values (R3 M5 minus M2 +0.73 at k_init 0.7 with p_holm 0.016, and -0.99 at k_init 1.5 with p_holm 0.027). These are single-seed results.

### 3.6 Seed stability and fresh seeds (arms S and F)

Arm S used replication seeds 22 and 33 (pooled per draw) for the replication claim. The discovery seed 11 is shown separately and not pooled into it.

| Region | Seed 11 | Seed 22 | Seed 33 | Pooled 22 and 33 |
|---|---|---|---|---|
| R1 test | -0.41 (10 of 10) | -0.82 (9 of 10) | +0.115 (4 of 10) | -0.352, 7 of 10, p_holm 0.070, not below 0.05 |
| R2 test | -0.29 (7 of 10) | -0.66 (10 of 10) | -0.12 (4 of 10) | -0.389, 9 of 10, p_holm 0.020 |

Pooling all three seeds gives R1 -0.371 with p_holm 0.020, but that pool contains the seed that suggested the effect, so it is labelled and not used as replication.

Arm F used five new optimiser seeds (44, 55, 66, 77, 88) at two settings of the base learning rate. The p values average the five seeds within each draw and then sign-flip over draws, so they hold for these five seeds only. A seed-level sign test over five seeds cannot go below 0.0625, so the R2 p_holm of 0.035 is not a seed-level result. The seed counts are the better summary. M5 minus M2 log RMSE on the test split:

| Region | lr | Mean difference | Draws with M5 lower | Between-seed sd | Seeds with M5 lower | p_holm |
|---|---|---|---|---|---|---|
| R1 | 0.012 | +0.056 | 5 of 10 | 0.80 | 3 of 5 | 1.00 |
| R1 | 0.024 | +0.221 | 2 of 10 | 0.42 | 3 of 5 | 1.00 |
| R2 | 0.012 | -0.415 | 10 of 10 | 0.26 | 5 of 5 | 0.035 |
| R2 | 0.024 | -0.594 | 10 of 10 | 0.17 | 5 of 5 | 0.035 |

The result depends on the regime. In R1 M5 ties M2 at the standard rate and is worse on average at the higher rate (the out-of-distribution energy split shows +0.394 with p_holm 0.035). A mixed comparison of M5 at lr 0.012 against M2 at lr 0.024 gives +0.854 in R1 (0 of 10 draws lower, p_holm 0.035) and -0.547 in R2 (10 of 10, p_holm 0.035), so a lower rate for M5 does not rescue it in R1. In R2 M5 is lower under every fresh seed on the test split. On the R2 energy split at lr 0.024 the difference is -0.029 with p_holm 1.0. The between-seed spread in R1 is as large as the effect, and individual seeds range from about +0.93 to -0.74, so the single-seed R1 gain seen earlier does not replicate.

### 3.7 Very small data and noise (arms H and N), base optimiser only

- n_train of 2 and 5 trajectories: M2 still beats M0 by 4.7 and 5.2 log units in R1 and by 2.1 and 2.3 in R2, in 10 of 10 draws. M0 stays at its model-error floor. No data-scarcity crossover appears even at n = 2. M5 is worse than M2 in all four comparisons here (+0.93 to +1.37, at most 1 of 10 draws lower). At n = 2 the validation set is larger than the training set, which affects early stopping.
- Observation noise of 0.003, 0.01 and 0.03 on training and validation states: the gap between the hybrid models and M0 shrinks with noise (M2 minus M0 in R1 falls from -4.1 at 0.003 to -1.6 at 0.03 at n = 10) but M2 stays ahead in 10 of 10 draws at every level. M1 and M2 become indistinguishable at sigma 0.03. None of the 48 noise tests falls below 0.05 after Holm (the smallest adjusted p is 0.094), so the noise results are descriptive. Noisy validation also changes when each model stops. In R1 at n = 10 and sigma 0.03 the mean best step is 94 for M2 and 150 for M5. Noise was never run at the tuned optimiser.

## 4. What this supports in practice

1. A fitted physical constant from a physics plus neural residual model is not evidence of physics recovery unless the model is gauge fixed or the residual's linear slope is reported. This is the best supported result here. It holds in both regimes and in every arm that varies k_init (base, G, K, L, P and Z). Arms H, N and F do not vary k_init. Report k together with the residual slope, and prefer the data-weighted index over the origin index. The data-weighted index is not exactly zero for a well identified M5 (-0.044 in R1 and +0.079 in R2 in the tuned cells), so differences of that size are noise level.
2. Exploratory, one post hoc multiplier: with M5 and a faster k rate (10 or more), fitted k is close to the identified value regardless of start. A fast k rate also moves M2 toward 1, so this is a statement about optimiser plus gauge fix together. Forecast quality at the tuned optimiser is regime dependent (tie or worse in R1, better in R2 across fresh seeds on the test split). The confirmatory result at the registered budget is that M5 forecasts worse.
3. A residual knockout test (scale the residual to 0, 0.5, 1, 1.5) is cheap and shows how much of the forecast the residual carries. It reflects both identification and how the stiffness was split, so read it next to the hidden stiffness indices.

## 5. Limits

- One synthetic family: scalar springs on graphs, generated locally, one residual width. Nothing here carries to measured systems without new data.
- 10 draws. The exact sign-flip test has a smallest possible two-sided p of 0.00195. Pooling the 26 confirmatory tests into one family would give 0.0508 for the smallest adjusted p.
- Draws within a cell use one optimiser seed (FE uses two) and are not matched on initialisation, so inference is conditional on the seed. Arm F gives five more seeds for the M5 versus M2 forecast question only. Single-seed forecast differences in arms K, Z and G are within the seed spread seen in arm F.
- The k rate multiplier of 10 was chosen after seeing base results and M2 received the same multiplier. Arm L maps the dose but is itself post hoc.
- Exploratory arms use the same vocabulary as the confirmatory ones. Read "rejected" in them as p_holm below 0.05 within the arm.
- Arms S and F pool seeds inside each draw, so their p values hold only for those seeds. Amendment A1 describes p values as unadjusted, but the analysis applies Holm inside each arm.
- k_eff = k + residual slope is an identity, so "which part is physics" depends on the convention. FE k-error restates FB.
- The noise arm was not run at the tuned optimiser, and the validation set is larger than the training set at n = 2.

## 6. What changed from the first draft

- Removed the phrase saying M5 removes the freedom by construction. It zeroes the slope at the origin only.
- Removed the "optimisation artefact" wording and added the 720 iteration, x1 row that still shows M5 worse.
- Added the data-weighted index next to the origin index.
- Added arms L, P, Z and F, the failed pre-registered expectation, the replication seeds only for arm S, the knockout confound and the withdrawn data-efficiency wording.
- Second review pass: restored the adverse arm F row, the arm H and N results, the seed conditioning statement and the single-seed caveats, and narrowed several sentences (k error ranges, the x100 pull on M2, the M4 versus M5 comparison, "every arm", "every fresh seed").

## 7. Reproduce

```
cd physics-residual-identifiability
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m e2lab.phase22_gauge init --root .
python -m e2lab.phase22_gauge train --root . --arm all  --budget 140 --workers 4   # repeat until left is 0
python -m e2lab.phase22_gauge train --root . --arm ext  --budget 140 --workers 4
python -m e2lab.phase22_gauge train --root . --arm ext2 --budget 140 --workers 4
python -m e2lab.phase22_gauge train --root . --arm ext3 --budget 140 --workers 4
python -m e2lab.phase22_gauge eval  --root . --budget 150 --workers 4
python -m e2lab.phase22_analysis --root .
python -m e2lab.phase22_ext_analysis --root .
python scripts/build_gauge_lab.py .
python scripts/make_phase22_figures.py .
```

Tests: `tests/test_physcope_phase22.py` (backend) and `app/frontend/tests/gauge_lab.test.ts` plus `tests/ui/run.mjs` (frontend). The app serves the same numbers at `/api/research/phase22` and `/api/research/phase22/lab` after checking the stored hashes.

Figures: `figures/phase22/fig1_fitted_k_vs_k_init.png`, `fig2_m5_optimisation.png`, `fig3_data_efficiency.png`, `fig4_noise.png`, `fig5_dose_response.png`, `fig6_fresh_seeds.png`.
