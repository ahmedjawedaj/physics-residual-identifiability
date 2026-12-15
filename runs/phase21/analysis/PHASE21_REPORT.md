# Phase 21: matched-budget comparison of M0 to M4 and the 2025 projection port

Scope: ten locally generated synthetic data draws from one six-node spring-graph mechanism, regimes R1 and R2 for the primary family, R0 and R3 as default-hyperparameter controls. Not external data, not a physical measurement, not independently reproduced. The protocol, the amendment A1 and the evaluation definitions were frozen and hashed before the data they govern were read. Every number below is computed by `e2lab/matched_budget21_analysis.py` from the per-run records.

## 1. Primary family (14 tests, Holm)

Unit: data draw (10). Value per draw: mean over optimizer seeds 11, 22 and 33 of the tuned arm. A negative difference means the first method has the lower error. Amendment A2 (written in the analysis protocol) replaced the frozen five-seed mean with the three seeds every method has, because M0 only has three.

| metric | regime | comparison | first | second | mean diff | first lower | p raw | p Holm | reject |
|---|---|---|---|---|---|---|---|---|---|
| position rmse step50 test | R1 | M4 minus M2 | 3.32e-04 | 1.57e-04 | 1.74e-04 | 0/10 | 0.0020 | 0.0273 | yes |
| position rmse step50 test | R1 | P25 minus M2 | 3.25e-04 | 1.57e-04 | 1.68e-04 | 0/10 | 0.0020 | 0.0273 | yes |
| position rmse step50 test | R1 | P25 minus M4 | 3.25e-04 | 3.32e-04 | -6.69e-06 | 5/10 | 0.7656 | 1.0000 | no |
| position rmse step50 test | R1 | M2 minus M0 | 1.57e-04 | 0.05453 | -0.05438 | 10/10 | 0.0020 | 0.0273 | yes |
| abs fitted k error vs 1 | R1 | M4 minus M2 | 0.22402 | 0.22320 | 8.13e-04 | 5/10 | 0.4668 | 1.0000 | no |
| abs fitted k error vs 1 | R1 | P25 minus M2 | 0.24070 | 0.22320 | 0.01749 | 0/10 | 0.0020 | 0.0273 | yes |
| abs fitted k error vs 1 | R1 | P25 minus M4 | 0.24070 | 0.22402 | 0.01668 | 0/10 | 0.0020 | 0.0273 | yes |
| position rmse step50 test | R2 | M4 minus M2 | 0.00144 | 9.77e-04 | 4.61e-04 | 1/10 | 0.0039 | 0.0273 | yes |
| position rmse step50 test | R2 | P25 minus M2 | 0.00136 | 9.77e-04 | 3.82e-04 | 1/10 | 0.0039 | 0.0273 | yes |
| position rmse step50 test | R2 | P25 minus M4 | 0.00136 | 0.00144 | -7.89e-05 | 4/10 | 0.5586 | 1.0000 | no |
| position rmse step50 test | R2 | M2 minus M0 | 9.77e-04 | 0.02023 | -0.01925 | 10/10 | 0.0020 | 0.0273 | yes |
| abs fitted k error vs 1 | R2 | M4 minus M2 | 0.07257 | 0.21445 | -0.14188 | 10/10 | 0.0020 | 0.0273 | yes |
| abs fitted k error vs 1 | R2 | P25 minus M2 | 0.21748 | 0.21445 | 0.00303 | 6/10 | 0.6992 | 1.0000 | no |
| abs fitted k error vs 1 | R2 | P25 minus M4 | 0.21748 | 0.07257 | 0.14490 | 0/10 | 0.0020 | 0.0273 | yes |

Figure 1 shows the per-draw differences. Rejections: 10 of 14 with seeds 11, 22, 33 and 11 of 14 with every available seed (sensitivity). Tests whose decision differs between the two: R1 abs fitted k error vs 1 M4 minus M2. With ten draws the smallest possible exact p is 0.00195, so Holm over 14 tests can at best reach 0.0273.

![primary tests](figures/fig1_primary_tests.png)

### Reading of the primary results

- R1: M4 minus M2 forecast difference 1.74e-04 (M2 lower in 10 of 10 draws, Holm p 0.027). P25 minus M4 forecast difference -6.69e-06 (Holm p 1.000). Fitted-k error M4 minus M2 8.13e-04 (Holm p 1.000), P25 minus M4 0.01668 (Holm p 0.027).
- R2: M4 minus M2 forecast difference 4.61e-04 (M2 lower in 9 of 10 draws, Holm p 0.027). P25 minus M4 forecast difference -7.89e-05 (Holm p 1.000). Fitted-k error M4 minus M2 -0.14188 (Holm p 0.027), P25 minus M4 0.14490 (Holm p 0.027).

## 2. Forecast error tables (tuned arm, R1 and R2, mean over 10 draws of the per-draw seed mean)

**test** (position RMSE at step 10, 50, 100, 200, and the share of trajectories above 0.10 at step 200)

| regime | method | h10 | h50 | h100 | h200 | failure rate |
|---|---|---|---|---|---|---|
| R1 | M0 | 0.00448 | 0.05453 | 0.12550 | 0.17130 | 0.888 |
| R1 | M1 | 3.37e-04 | 8.38e-04 | 8.26e-04 | 7.84e-04 | 0.000 |
| R1 | M2 | 4.39e-05 | 1.57e-04 | 1.74e-04 | 1.67e-04 | 0.000 |
| R1 | M3 | 7.23e-05 | 3.09e-04 | 3.09e-04 | 2.96e-04 | 0.000 |
| R1 | M4 | 7.18e-05 | 3.32e-04 | 4.76e-04 | 7.29e-04 | 0.000 |
| R1 | P25 | 8.42e-05 | 3.25e-04 | 3.31e-04 | 3.38e-04 | 0.000 |
| R2 | M0 | 0.00491 | 0.02023 | 0.02765 | 0.06615 | 0.095 |
| R2 | M1 | 4.85e-04 | 0.00259 | 0.00401 | 0.00799 | 0.000 |
| R2 | M2 | 2.10e-04 | 9.77e-04 | 0.00161 | 0.00321 | 0.000 |
| R2 | M3 | 2.78e-04 | 0.00140 | 0.00216 | 0.00454 | 0.000 |
| R2 | M4 | 3.04e-04 | 0.00144 | 0.00218 | 0.00512 | 0.000 |
| R2 | P25 | 2.59e-04 | 0.00136 | 0.00210 | 0.00442 | 0.000 |

**ood_energy** (position RMSE at step 10, 50, 100, 200, and the share of trajectories above 0.10 at step 200)

| regime | method | h10 | h50 | h100 | h200 | failure rate |
|---|---|---|---|---|---|---|
| R1 | M0 | 0.00580 | 0.10668 | 0.23830 | 0.33469 | 0.990 |
| R1 | M1 | 0.01098 | 0.02568 | 0.01886 | 0.01312 | 8.33e-04 |
| R1 | M2 | 0.00109 | 0.00291 | 0.00223 | 0.00148 | 0.000 |
| R1 | M3 | 0.00143 | 0.00563 | 0.00394 | 0.00248 | 0.000 |
| R1 | M4 | 7.99e-04 | 0.00414 | 0.00328 | 0.00214 | 0.000 |
| R1 | P25 | 0.00150 | 0.00595 | 0.00420 | 0.00267 | 0.000 |
| R2 | M0 | 0.06051 | 0.23825 | 0.40311 | 0.44600 | 0.817 |
| R2 | M1 | 0.03510 | 0.13689 | 0.25947 | 0.33729 | 0.557 |
| R2 | M2 | 0.02705 | 0.09674 | 0.19479 | 0.31117 | 0.412 |
| R2 | M3 | 0.02908 | 0.10762 | 0.21439 | 0.32333 | 0.471 |
| R2 | M4 | 0.02449 | 0.08609 | 0.17471 | 0.29217 | 0.372 |
| R2 | P25 | 0.02892 | 0.10720 | 0.21337 | 0.32298 | 0.462 |

**ood_size** (position RMSE at step 10, 50, 100, 200, and the share of trajectories above 0.10 at step 200)

| regime | method | h10 | h50 | h100 | h200 | failure rate |
|---|---|---|---|---|---|---|
| R1 | M0 | 0.00492 | 0.05641 | 0.12922 | 0.17273 | 0.901 |
| R1 | M1 | 3.63e-04 | 8.98e-04 | 8.56e-04 | 7.98e-04 | 0.000 |
| R1 | M2 | 4.73e-05 | 1.68e-04 | 1.76e-04 | 1.74e-04 | 0.000 |
| R1 | M3 | 7.70e-05 | 2.87e-04 | 3.03e-04 | 2.53e-04 | 0.000 |
| R1 | M4 | 7.52e-05 | 3.12e-04 | 4.59e-04 | 7.79e-04 | 0.000 |
| R1 | P25 | 8.86e-05 | 2.97e-04 | 3.19e-04 | 2.92e-04 | 0.000 |
| R2 | M0 | 0.00524 | 0.02235 | 0.02938 | 0.06551 | 0.092 |
| R2 | M1 | 5.61e-04 | 0.00339 | 0.00474 | 0.00893 | 0.000 |
| R2 | M2 | 2.43e-04 | 0.00135 | 0.00199 | 0.00343 | 0.000 |
| R2 | M3 | 3.17e-04 | 0.00188 | 0.00269 | 0.00520 | 0.000 |
| R2 | M4 | 3.40e-04 | 0.00166 | 0.00246 | 0.00540 | 0.000 |
| R2 | P25 | 3.00e-04 | 0.00179 | 0.00254 | 0.00476 | 0.000 |

**ood_topology** (position RMSE at step 10, 50, 100, 200, and the share of trajectories above 0.10 at step 200)

| regime | method | h10 | h50 | h100 | h200 | failure rate |
|---|---|---|---|---|---|---|
| R1 | M0 | 0.00533 | 0.05780 | 0.15435 | 0.15927 | 0.900 |
| R1 | M1 | 3.81e-04 | 9.55e-04 | 7.00e-04 | 7.94e-04 | 0.000 |
| R1 | M2 | 4.98e-05 | 1.75e-04 | 1.56e-04 | 1.73e-04 | 0.000 |
| R1 | M3 | 7.92e-05 | 3.13e-04 | 2.57e-04 | 2.54e-04 | 0.000 |
| R1 | M4 | 8.03e-05 | 3.37e-04 | 4.43e-04 | 7.95e-04 | 0.000 |
| R1 | P25 | 9.02e-05 | 3.28e-04 | 2.71e-04 | 2.94e-04 | 0.000 |
| R2 | M0 | 0.00551 | 0.02332 | 0.03231 | 0.06659 | 0.108 |
| R2 | M1 | 5.96e-04 | 0.00364 | 0.00516 | 0.01021 | 0.000 |
| R2 | M2 | 2.54e-04 | 0.00144 | 0.00227 | 0.00422 | 0.000 |
| R2 | M3 | 3.36e-04 | 0.00199 | 0.00311 | 0.00604 | 0.000 |
| R2 | M4 | 3.65e-04 | 0.00174 | 0.00277 | 0.00573 | 0.000 |
| R2 | P25 | 3.16e-04 | 0.00188 | 0.00287 | 0.00563 | 0.000 |

## 3. Identification (exploratory)

`k_eff` and `c_eff` are the total stiffness and damping slopes of the whole edge force near zero. They are identifiable even when the split between the known term k and the learned residual is not. True k_eff is k plus delta_k and true c_eff is c. Fitted k is the model's own known-term coefficient. Spearman is across the 30 (draw, seed) runs.

| regime | method | true k_eff | k_eff | abs err | true c_eff | c_eff | fitted k | abs err vs 1.0 | Spearman k err vs RMSE |
|---|---|---|---|---|---|---|---|---|---|
| R1 | M0 | 1.000 | 0.9231 | 0.0769 | 0.150 | 0.0000 | none | none | none |
| R1 | M1 | 1.000 | 0.9967 | 0.0033 | 0.150 | 0.1500 | none | none | none |
| R1 | M2 | 1.000 | 0.9999 | 3.31e-04 | 0.150 | 0.1498 | 0.777 | 0.223 | 0.32 |
| R1 | M3 | 1.000 | 0.9995 | 6.09e-04 | 0.150 | 0.1491 | none | none | none |
| R1 | M4 | 1.000 | 0.9977 | 0.0023 | 0.150 | 0.1489 | 0.776 | 0.224 | 0.07 |
| R1 | P25 | 1.000 | 0.9995 | 6.39e-04 | 0.150 | 0.1491 | 0.759 | 0.241 | -0.27 |
| R2 | M0 | 1.000 | 1.0724 | 0.0724 | 0.000 | 0.0000 | none | none | none |
| R2 | M1 | 1.000 | 0.9829 | 0.0171 | 0.000 | 7.15e-05 | none | none | none |
| R2 | M2 | 1.000 | 0.9964 | 0.0041 | 0.000 | 8.99e-05 | 0.786 | 0.214 | 0.70 |
| R2 | M3 | 1.000 | 0.9932 | 0.0068 | 0.000 | 1.46e-04 | none | none | none |
| R2 | M4 | 1.000 | 1.0009 | 0.0045 | 0.000 | 1.18e-04 | 0.984 | 0.073 | -0.29 |
| R2 | P25 | 1.000 | 0.9926 | 0.0074 | 0.000 | 2.25e-04 | 0.783 | 0.217 | -0.21 |

![fitted k vs rmse](figures/fig2_fitted_k_vs_rmse.png)

## 4. Inference-time stress (exploratory)

RMSE at step 200 (step 600 for the long horizon) and the ratio to the same model's undisturbed test RMSE at step 200, median over draws.

| regime | method | stress | step | RMSE | failure rate | ratio |
|---|---|---|---|---|---|---|
| R1 | M0 | init_noise_0.01 | 200 | 0.17707 | 0.909 | 1.0 |
| R1 | M0 | init_noise_0.03 | 200 | 0.21092 | 0.969 | 1.2 |
| R1 | M0 | velocity_from_positions | 200 | 0.65143 | 0.997 | 3.9 |
| R1 | M0 | heterogeneous_mass | 200 | 0.19542 | 0.933 | 1.2 |
| R1 | M0 | long_horizon_600 | 600 | 0.23264 | 0.968 | 1.4 |
| R1 | M1 | init_noise_0.01 | 200 | 0.04253 | 0.018 | 49.6 |
| R1 | M1 | init_noise_0.03 | 200 | 0.12089 | 0.412 | 147.4 |
| R1 | M1 | velocity_from_positions | 200 | 0.62154 | 0.925 | 728.6 |
| R1 | M1 | heterogeneous_mass | 200 | 0.08560 | 0.231 | 96.7 |
| R1 | M1 | long_horizon_600 | 600 | 0.00107 | 0.000 | 1.4 |
| R1 | M2 | init_noise_0.01 | 200 | 0.04253 | 0.018 | 282.8 |
| R1 | M2 | init_noise_0.03 | 200 | 0.12089 | 0.410 | 772.0 |
| R1 | M2 | velocity_from_positions | 200 | 0.62153 | 0.925 | 4218.1 |
| R1 | M2 | heterogeneous_mass | 200 | 0.08558 | 0.230 | 514.0 |
| R1 | M2 | long_horizon_600 | 600 | 1.71e-04 | 0.000 | 1.0 |
| R1 | M3 | init_noise_0.01 | 200 | 0.04253 | 0.018 | 135.8 |
| R1 | M3 | init_noise_0.03 | 200 | 0.12089 | 0.410 | 396.8 |
| R1 | M3 | velocity_from_positions | 200 | 0.62154 | 0.925 | 2097.7 |
| R1 | M3 | heterogeneous_mass | 200 | 0.08560 | 0.230 | 314.5 |
| R1 | M3 | long_horizon_600 | 600 | 3.15e-04 | 0.000 | 1.0 |
| R1 | M4 | init_noise_0.01 | 200 | 0.04254 | 0.018 | 56.9 |
| R1 | M4 | init_noise_0.03 | 200 | 0.12090 | 0.412 | 173.5 |
| R1 | M4 | velocity_from_positions | 200 | 0.62156 | 0.924 | 859.6 |
| R1 | M4 | heterogeneous_mass | 200 | 0.08562 | 0.230 | 112.6 |
| R1 | M4 | long_horizon_600 | 600 | 9.29e-04 | 0.000 | 1.3 |
| R1 | P25 | init_noise_0.01 | 200 | 0.04253 | 0.018 | 133.6 |
| R1 | P25 | init_noise_0.03 | 200 | 0.12089 | 0.410 | 347.0 |
| R1 | P25 | velocity_from_positions | 200 | 0.62154 | 0.925 | 2088.5 |
| R1 | P25 | heterogeneous_mass | 200 | 0.08560 | 0.230 | 270.2 |
| R1 | P25 | long_horizon_600 | 600 | 3.47e-04 | 0.000 | 1.0 |
| R2 | M0 | init_noise_0.01 | 200 | 0.07893 | 0.147 | 1.2 |
| R2 | M0 | init_noise_0.03 | 200 | 0.14415 | 0.598 | 2.3 |
| R2 | M0 | velocity_from_positions | 200 | 0.63132 | 0.983 | 10.2 |
| R2 | M0 | heterogeneous_mass | 200 | 0.18565 | 0.783 | 2.8 |
| R2 | M0 | long_horizon_600 | 600 | 0.12985 | 0.279 | 1.9 |
| R2 | M1 | init_noise_0.01 | 200 | 0.04335 | 0.018 | 5.7 |
| R2 | M1 | init_noise_0.03 | 200 | 0.12797 | 0.490 | 15.7 |
| R2 | M1 | velocity_from_positions | 200 | 0.62732 | 0.962 | 81.6 |
| R2 | M1 | heterogeneous_mass | 200 | 0.17401 | 0.735 | 20.9 |
| R2 | M1 | long_horizon_600 | 600 | 0.03063 | 0.017 | 3.4 |
| R2 | M2 | init_noise_0.01 | 200 | 0.04267 | 0.015 | 14.9 |
| R2 | M2 | init_noise_0.03 | 200 | 0.12787 | 0.485 | 43.4 |
| R2 | M2 | velocity_from_positions | 200 | 0.62727 | 0.961 | 205.1 |
| R2 | M2 | heterogeneous_mass | 200 | 0.17376 | 0.734 | 58.5 |
| R2 | M2 | long_horizon_600 | 600 | 0.01192 | 0.002 | 3.6 |
| R2 | M3 | init_noise_0.01 | 200 | 0.04283 | 0.016 | 9.4 |
| R2 | M3 | init_noise_0.03 | 200 | 0.12785 | 0.485 | 28.8 |
| R2 | M3 | velocity_from_positions | 200 | 0.62730 | 0.960 | 144.2 |
| R2 | M3 | heterogeneous_mass | 200 | 0.17399 | 0.731 | 39.7 |
| R2 | M3 | long_horizon_600 | 600 | 0.01676 | 0.006 | 3.3 |
| R2 | M4 | init_noise_0.01 | 200 | 0.04284 | 0.015 | 8.3 |
| R2 | M4 | init_noise_0.03 | 200 | 0.12783 | 0.485 | 26.3 |
| R2 | M4 | velocity_from_positions | 200 | 0.62730 | 0.962 | 126.8 |
| R2 | M4 | heterogeneous_mass | 200 | 0.17400 | 0.738 | 33.8 |
| R2 | M4 | long_horizon_600 | 600 | 0.01598 | 0.005 | 3.1 |
| R2 | P25 | init_noise_0.01 | 200 | 0.04281 | 0.016 | 10.5 |
| R2 | P25 | init_noise_0.03 | 200 | 0.12787 | 0.486 | 29.8 |
| R2 | P25 | velocity_from_positions | 200 | 0.62729 | 0.960 | 152.7 |
| R2 | P25 | heterogeneous_mass | 200 | 0.17388 | 0.731 | 39.4 |
| R2 | P25 | long_horizon_600 | 600 | 0.01658 | 0.007 | 3.2 |

The ratio is relative to each model's own undisturbed error, so a model with a poor baseline (M0) looks robust here. Read the RMSE column for absolute levels.

![stress](figures/fig5_inference_stress.png)

## 5. Tuned against default hyperparameters, and the oracle gap (exploratory)

| regime method | tuned | default | tuned minus default | tuned lower | p (uncorrected) |
|---|---|---|---|---|---|
| R1 M0 | 0.05455 | 0.05394 | 6.11e-04 | 3/10 | 0.3750 |
| R1 M1 | 8.06e-04 | 9.75e-04 | -1.69e-04 | 6/10 | 0.0312 |
| R1 M2 | 1.76e-04 | 3.52e-04 | -1.77e-04 | 10/10 | 0.0020 |
| R1 M3 | 3.45e-04 | 3.45e-04 | 5.32e-07 | 3/10 | 0.9297 |
| R1 M4 | 3.73e-04 | 6.46e-04 | -2.73e-04 | 9/10 | 0.0039 |
| R1 P25 | 3.64e-04 | 3.53e-04 | 1.15e-05 | 3/10 | 0.3359 |
| R2 M0 | 0.02012 | 0.02016 | -4.28e-05 | 4/10 | 0.8281 |
| R2 M1 | 0.00260 | 0.00339 | -7.90e-04 | 9/10 | 0.0039 |
| R2 M2 | 0.00101 | 0.00139 | -3.80e-04 | 6/10 | 0.0312 |
| R2 M3 | 0.00149 | 0.00140 | 8.81e-05 | 2/10 | 0.2539 |
| R2 M4 | 0.00136 | 0.00178 | -4.17e-04 | 9/10 | 0.0527 |
| R2 P25 | 0.00144 | 0.00137 | 6.39e-05 | 2/10 | 0.2344 |

O2 fixes k at the true 1.0 (non-deployable). Default-arm O2 RMSE at step 50: R1 2.75e-04, R2 6.16e-04. Difference of each method (default hyperparameters) minus O2:

| regime method | mean diff | method lower | p (uncorrected) |
|---|---|---|---|
| R1 M2 | 7.68e-05 | 2/10 | 0.0078 |
| R1 M4 | 3.71e-04 | 0/10 | 0.0020 |
| R1 P25 | 7.76e-05 | 1/10 | 0.0098 |
| R2 M2 | 7.74e-04 | 1/10 | 0.0039 |
| R2 M4 | 0.00116 | 0/10 | 0.0020 |
| R2 P25 | 7.58e-04 | 0/10 | 0.0020 |

## 6. Ablations (exploratory, 5 draws, seed 11)

Base is hidden 16, 180 iterations, horizon 5 with the default penalty. Differences are paired by draw.

| regime | method | variant | RMSE50 | abs k err | RMSE diff vs base | lower than base |
|---|---|---|---|---|---|---|
| R1 | M2 | base | 3.16e-04 | 0.240 |  |  |
| R1 | M2 | hidden=4 | 1.35e-04 | 0.239 | -1.81e-04 | 5/5 |
| R1 | M2 | hidden=8 | 3.75e-04 | 0.243 | 5.90e-05 | 2/5 |
| R1 | M2 | hidden=32 | 6.43e-04 | 0.258 | 3.28e-04 | 1/5 |
| R1 | M2 | hidden=64 | 4.42e-04 | 0.258 | 1.26e-04 | 1/5 |
| R1 | M2 | iterations=90 | 7.52e-04 | 0.240 | 4.37e-04 | 0/5 |
| R1 | M2 | iterations=360 | 2.67e-04 | 0.240 | -4.82e-05 | 4/5 |
| R1 | M2 | iterations=720 | 1.20e-04 | 0.240 | -1.96e-04 | 5/5 |
| R1 | M2 | horizon=3 | 3.16e-04 | 0.241 | 2.05e-07 | 3/5 |
| R1 | M2 | horizon=10 | 3.00e-04 | 0.241 | -1.55e-05 | 3/5 |
| R1 | M4 | base | 7.01e-04 | 0.182 |  |  |
| R1 | M4 | hidden=4 | 7.34e-04 | 0.194 | 3.27e-05 | 2/5 |
| R1 | M4 | hidden=8 | 7.81e-04 | 0.190 | 7.97e-05 | 2/5 |
| R1 | M4 | hidden=32 | 7.84e-04 | 0.182 | 8.25e-05 | 3/5 |
| R1 | M4 | hidden=64 | 7.05e-04 | 0.196 | 4.04e-06 | 3/5 |
| R1 | M4 | iterations=90 | 8.61e-04 | 0.217 | 1.60e-04 | 2/5 |
| R1 | M4 | iterations=360 | 3.54e-04 | 0.102 | -3.47e-04 | 5/5 |
| R1 | M4 | iterations=720 | 2.36e-04 | 0.046 | -4.66e-04 | 5/5 |
| R1 | M4 | horizon=3 | 5.89e-04 | 0.194 | -1.12e-04 | 5/5 |
| R1 | M4 | horizon=10 | 8.42e-04 | 0.159 | 1.41e-04 | 0/5 |
| R1 | P25 | base | 3.41e-04 | 0.236 |  |  |
| R1 | P25 | hidden=4 | 1.28e-04 | 0.236 | -2.13e-04 | 5/5 |
| R1 | P25 | hidden=8 | 3.17e-04 | 0.239 | -2.39e-05 | 4/5 |
| R1 | P25 | hidden=32 | 5.45e-04 | 0.252 | 2.04e-04 | 1/5 |
| R1 | P25 | hidden=64 | 4.09e-04 | 0.254 | 6.85e-05 | 1/5 |
| R1 | P25 | iterations=90 | 7.46e-04 | 0.239 | 4.05e-04 | 0/5 |
| R1 | P25 | iterations=360 | 2.57e-04 | 0.230 | -8.39e-05 | 4/5 |
| R1 | P25 | iterations=720 | 1.15e-04 | 0.204 | -2.26e-04 | 5/5 |
| R1 | P25 | horizon=3 | 3.33e-04 | 0.238 | -8.21e-06 | 3/5 |
| R1 | P25 | horizon=10 | 3.12e-04 | 0.235 | -2.90e-05 | 3/5 |
| R2 | M2 | base | 0.00180 | 0.244 |  |  |
| R2 | M2 | hidden=4 | 0.00302 | 0.233 | 0.00122 | 1/5 |
| R2 | M2 | hidden=8 | 0.00174 | 0.241 | -6.02e-05 | 2/5 |
| R2 | M2 | hidden=32 | 0.00161 | 0.247 | -1.95e-04 | 4/5 |
| R2 | M2 | hidden=64 | 0.00154 | 0.251 | -2.61e-04 | 4/5 |
| R2 | M2 | iterations=90 | 0.00202 | 0.244 | 2.20e-04 | 2/5 |
| R2 | M2 | iterations=360 | 0.00137 | 0.242 | -4.32e-04 | 4/5 |
| R2 | M2 | iterations=720 | 8.68e-04 | 0.239 | -9.33e-04 | 5/5 |
| R2 | M2 | horizon=3 | 0.00174 | 0.244 | -6.06e-05 | 3/5 |
| R2 | M2 | horizon=10 | 0.00168 | 0.243 | -1.17e-04 | 4/5 |
| R2 | M4 | base | 0.00187 | 0.201 |  |  |
| R2 | M4 | hidden=4 | 0.00215 | 0.182 | 2.80e-04 | 0/5 |
| R2 | M4 | hidden=8 | 0.00206 | 0.188 | 1.89e-04 | 0/5 |
| R2 | M4 | hidden=32 | 0.00173 | 0.188 | -1.41e-04 | 5/5 |
| R2 | M4 | hidden=64 | 0.00185 | 0.184 | -2.03e-05 | 3/5 |
| R2 | M4 | iterations=90 | 0.00415 | 0.226 | 0.00228 | 0/5 |
| R2 | M4 | iterations=360 | 0.00129 | 0.094 | -5.80e-04 | 5/5 |
| R2 | M4 | iterations=720 | 3.10e-04 | 0.021 | -0.00156 | 5/5 |
| R2 | M4 | horizon=3 | 0.00181 | 0.201 | -5.53e-05 | 4/5 |
| R2 | M4 | horizon=10 | 0.00211 | 0.181 | 2.38e-04 | 1/5 |
| R2 | P25 | base | 0.00172 | 0.229 |  |  |
| R2 | P25 | hidden=4 | 0.00298 | 0.221 | 0.00125 | 0/5 |
| R2 | P25 | hidden=8 | 0.00186 | 0.228 | 1.36e-04 | 2/5 |
| R2 | P25 | hidden=32 | 0.00138 | 0.230 | -3.49e-04 | 5/5 |
| R2 | P25 | hidden=64 | 0.00150 | 0.234 | -2.25e-04 | 4/5 |
| R2 | P25 | iterations=90 | 0.00188 | 0.237 | 1.57e-04 | 1/5 |
| R2 | P25 | iterations=360 | 0.00143 | 0.210 | -2.97e-04 | 4/5 |
| R2 | P25 | iterations=720 | 6.20e-04 | 0.108 | -0.00111 | 5/5 |
| R2 | P25 | horizon=3 | 0.00181 | 0.232 | 8.97e-05 | 3/5 |
| R2 | P25 | horizon=10 | 0.00162 | 0.226 | -1.04e-04 | 4/5 |

Budget sensitivity: for M4 in R2, 720 iterations give RMSE50 3.10e-04 and fitted-k error 0.021, against 0.00187 and 0.201 at the common 180. The primary conclusions therefore hold at the common 180-iteration budget and should not be read as statements about converged models.

![iterations](figures/fig4_iterations_ablation.png)

## 7. Ensemble calibration (exploratory, M2, M4 and P25, five members per draw)

| regime | method | step | coverage at nominal 90 | ECE | CRPS | conformal coverage | conformal width | Gaussian 90 width |
|---|---|---|---|---|---|---|---|---|
| R1 | M2 | 10 | 0.962 | 0.126 | 1.41e-05 | 0.897 | 7.21e-05 | 1.05e-04 |
| R1 | M2 | 50 | 0.977 | 0.135 | 4.91e-05 | 0.907 | 2.66e-04 | 3.91e-04 |
| R1 | M2 | 200 | 0.984 | 0.208 | 4.83e-05 | 0.899 | 2.69e-04 | 4.87e-04 |
| R1 | M4 | 10 | 0.595 | 0.201 | 3.27e-05 | 0.887 | 2.62e-04 | 1.29e-04 |
| R1 | M4 | 50 | 0.650 | 0.164 | 1.48e-04 | 0.906 | 0.00117 | 5.97e-04 |
| R1 | M4 | 200 | 0.317 | 0.369 | 4.47e-04 | 0.892 | 0.00198 | 8.14e-04 |
| R1 | P25 | 10 | 0.815 | 0.104 | 2.86e-05 | 0.878 | 1.57e-04 | 1.34e-04 |
| R1 | P25 | 50 | 0.853 | 0.096 | 9.68e-05 | 0.883 | 5.90e-04 | 5.76e-04 |
| R1 | P25 | 200 | 0.881 | 0.106 | 1.17e-04 | 0.904 | 6.90e-04 | 7.30e-04 |
| R2 | M2 | 10 | 0.710 | 0.191 | 8.85e-05 | 0.897 | 4.74e-04 | 3.28e-04 |
| R2 | M2 | 50 | 0.724 | 0.190 | 4.50e-04 | 0.902 | 0.00249 | 0.00169 |
| R2 | M2 | 200 | 0.785 | 0.151 | 0.00144 | 0.892 | 0.00836 | 0.00674 |
| R2 | M4 | 10 | 0.668 | 0.198 | 1.26e-04 | 0.875 | 5.57e-04 | 3.84e-04 |
| R2 | M4 | 50 | 0.694 | 0.151 | 6.12e-04 | 0.897 | 0.00313 | 0.00204 |
| R2 | M4 | 200 | 0.745 | 0.141 | 0.00218 | 0.896 | 0.01141 | 0.00820 |
| R2 | P25 | 10 | 0.440 | 0.297 | 1.34e-04 | 0.890 | 8.57e-04 | 3.63e-04 |
| R2 | P25 | 50 | 0.493 | 0.271 | 7.06e-04 | 0.895 | 0.00440 | 0.00194 |
| R2 | P25 | 200 | 0.609 | 0.193 | 0.00220 | 0.883 | 0.01617 | 0.00763 |

![calibration](figures/fig3_calibration_step50.png)

## 8. Failure detection (exploratory)

The frozen label is an ensemble-mean position RMSE above 0.10 at step 200. On the test split no trajectory meets it, so AUROC is undefined there. The same detector was scored on the OOD splits, where failures exist only in R2 ood_energy.

| regime | method | split | failure prevalence | failures of 400 | AUROC std step 200 | AUROC std step 50 |
|---|---|---|---|---|---|---|
| R1 | M2 | ood_energy | 0.000 | 0 | n/a | n/a |
| R1 | M2 | ood_size | 0.000 | 0 | n/a | n/a |
| R1 | M2 | ood_topology | 0.000 | 0 | n/a | n/a |
| R1 | M4 | ood_energy | 0.000 | 0 | n/a | n/a |
| R1 | M4 | ood_size | 0.000 | 0 | n/a | n/a |
| R1 | M4 | ood_topology | 0.000 | 0 | n/a | n/a |
| R1 | P25 | ood_energy | 0.000 | 0 | n/a | n/a |
| R1 | P25 | ood_size | 0.000 | 0 | n/a | n/a |
| R1 | P25 | ood_topology | 0.000 | 0 | n/a | n/a |
| R2 | M2 | ood_energy | 0.422 | 169 | 0.933 | 0.945 |
| R2 | M2 | ood_size | 0.000 | 0 | n/a | n/a |
| R2 | M2 | ood_topology | 0.000 | 0 | n/a | n/a |
| R2 | M4 | ood_energy | 0.390 | 156 | 0.918 | 0.926 |
| R2 | M4 | ood_size | 0.000 | 0 | n/a | n/a |
| R2 | M4 | ood_topology | 0.000 | 0 | n/a | n/a |
| R2 | P25 | ood_energy | 0.485 | 194 | 0.934 | 0.941 |
| R2 | P25 | ood_size | 0.000 | 0 | n/a | n/a |
| R2 | P25 | ood_topology | 0.000 | 0 | n/a | n/a |

## 9. R0 and R3 controls (default hyperparameters, seed 11, exploratory)

| regime method | RMSE50 mean | sd over draws | abs fitted k err | k_eff | c_eff |
|---|---|---|---|---|---|
| R0 M0 | 1.51e-05 | 5.33e-06 | n/a | 1.0000 | 0.0000 |
| R0 M1 | 0.00262 | 8.65e-04 | n/a | 0.9844 | -2.63e-04 |
| R0 M2 | 4.81e-04 | 1.52e-04 | 0.244 | 0.9972 | 1.52e-04 |
| R0 M3 | 4.57e-04 | 1.86e-04 | n/a | 0.9972 | 6.76e-05 |
| R0 M4 | 0.00110 | 2.05e-04 | 0.210 | 0.9935 | -8.95e-05 |
| R0 P25 | 5.73e-04 | 2.05e-04 | 0.231 | 0.9969 | -5.22e-05 |
| R3 M0 | 1.69e-04 | 8.90e-05 | n/a | 1.3005 | 0.0000 |
| R3 M1 | 0.00270 | 5.19e-04 | n/a | 1.2775 | 1.28e-04 |
| R3 M2 | 0.00116 | 2.06e-04 | 0.229 | 1.2903 | -7.06e-04 |
| R3 M3 | 0.00114 | 1.88e-04 | n/a | 1.2902 | -0.0011 |
| R3 M4 | 0.00341 | 4.09e-04 | 0.166 | 1.2753 | -0.0015 |
| R3 P25 | 0.00135 | 3.04e-04 | 0.211 | 1.2891 | -9.71e-04 |

R3 has an exact decomposition ambiguity by construction, so a fitted k near 1.0 or near 1.3 is not evidence of correct recovery there. k_eff is the quantity to read.

## 10. Run accounting and limits

- Training jobs: tune 480, final 480, default 400, ablation 270 unique jobs. Failed or non-finite jobs: 0.
- Amendment A1 cut the tuning regimes to R1 and R2 and reduced default and ablation arms. The unused R0 and R3 tuning jobs are not selected from.
- Amendment A2 (analysis protocol) uses seeds 11, 22, 33 for the primary unit. The five-seed version is in the sensitivity block of `ANALYSIS.json`.
- Ten draws give a smallest exact two-sided p of 0.00195. Intervals and every quantity outside the primary family are exploratory.
- One mechanism family, scalar-coordinate graph, local generator. No claim about real systems.
