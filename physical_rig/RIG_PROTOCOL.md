# D4 physical rig: build, collection and acceptance protocol

Status: ready to execute. No physical data exist yet. Nothing in this folder counts as measured data. The demo set written by `make_demo_rig.py` is synthetic and the validator refuses to call it D4 evidence.

Gate text (from `RESEARCH_RELEASE_2_GATES.md`): raw measurements from a physical apparatus with sensor specs, calibration record, noise estimate, and a held-out test session recorded after the model is frozen.

## 1. What you need

| Item | Minimum | Note |
|:--|:--|:--|
| Masses | 2 coupled masses | Carts on a low-friction rail, or masses hanging from springs. Two mass configurations (change one mass by a known amount). |
| Springs | 3 sets with different stiffness | Measure stiffness yourself (hang known weights, record extension, fit a line). Record the fit and its uncertainty. |
| Sensor | One camera at 60 fps or more, or a laser or encoder | Camera: fixed mount, coloured marker per mass, a ruler or checkerboard in frame for scale. |
| Clock check | One flash or clap visible in video and audio | Gives the timestamp offset in the calibration record. |
| Spare time | About two sessions of two hours | Plus one held-out session after the freeze. |

Safety: use light masses and springs that cannot snap back at a face. Wear eye protection.

## 2. Design

Collect at least 100 usable trials. The default design is 3 spring sets x 3 release displacements x 2 mass configurations x 6 repeats = 108 trials. Repeats 1 to 4 of every condition go in development sessions. Repeats 5 and 6 go in the held-out session, which is recorded only after the freeze (section 4). Every condition then has at least 5 usable repeats and at least 30 trials are held out.

Each trial: hold the masses still at the release displacement for at least 1 second (this is the rest segment used for the noise estimate), release, record at least 5 seconds of free motion. Do not touch the rig during the trial.

## 3. Calibration and noise

1. Calibration before the first session and again after the last one. Use a known displacement set (ruler marks at 0, 5 and 10 cm). Record the fit of measured against known and the residual RMS. Record the timestamp offset from the flash check.
2. Noise estimate: the standard deviation of the rest segment of each trial (mean removed). The validator compares it with the sensor's declared noise and flags a mismatch beyond a factor of 2.
3. Keep raw video and the tracking script. Save tracking confidence and missing-frame flags in each trial CSV.

## 4. Freeze rule

Before any held-out trial is recorded:

1. Pick the frozen model set from the project (use the project model manifest, which the API health check matched 60 of 60). Write the manifest hash and the time into `freeze` in `manifest.json`.
2. Write the analysis plan below into a file and commit its sha256 into `freeze.analysis_plan_sha256` in the same record. Do not look at held-out data before the plan is hashed.
3. No retuning on held-out trials. If a development trial shows the model needs refitting, that restarts the freeze and the held-out session has to be recorded later.

Analysis plan (fill in the primary comparison before the freeze): forecast the observed position of the last mass over a fixed horizon from the first part of each trial, report RMSE per condition for each frozen model, and compare models with the same paired sign-flip test used in Phase 21 over condition-level means. Fine-tuning on rig data is a separate experiment and needs configuration-level isolation between train and test.

## 5. Dataset layout

```
rig_dataset/
  manifest.json
  calibration/cal_before.csv, cal_after.csv
  trials/T001.csv ...        columns: t, x1, x2, tracking_conf, missing
```

`manifest.json` fields: `origin` ("physical"), `apparatus`, `sensors` (name, type, model, resolution, sample_rate_hz, declared_noise_std, unit), `calibration` (before and after, each with scale, timestamp offset, residual RMS, time, file), `freeze` (model_manifest_sha256, analysis_plan_sha256, frozen_at, statement), `sessions` (id, role dev or heldout, time), `trials` (id, session, spring_config, mass_config, displacement_m, repeat, file, sha256, usable, rest_segment as sample indices) and `attestation` (recorded_by, date, statement, filled in by the person who ran the rig). `physical_rig/make_demo_rig.py` writes a complete synthetic example you can copy.

## 6. Check it

```
python physical_rig/rig_validate.py path/to/rig_dataset --json rig_report.json
```

Passing means: specs, calibration before and after, freeze before held-out, at least 100 usable trials, at least 30 held out, coverage of every condition, hashes, steady sampling and a believable noise level. `d4_evidence_complete` also needs `origin` physical and a filled attestation. The validator cannot detect a faked "physical" dataset. That is why a named person attests, and why the independent reviewer should ask to see the rig.

## 6b. Evaluate the frozen models on the rig data

```
python physical_rig/rig_eval.py path/to/rig_dataset --out rig_eval_report.json
```

The plan is `physical_rig/analysis_plan.json` (id RIG_ZEROSHOT_V1). Before any held-out trial is recorded, write the sha256 of that file into `freeze.analysis_plan_sha256` next to `freeze.model_manifest_sha256`. For physical data the evaluator refuses to run unless both hashes match, so a plan edited after the freeze is caught. Also set `apparatus.equilibrium_zeroed` to true (positions are metres from the rest equilibrium) and give every sensor the unit `m`.

What the code enforces:

- The dataset must pass the validator. A synthetic demo set is refused unless `--allow-demo` is given, and then every output carries the stamp "SYNTHETIC DEMO, NOT MEASURED, NOT D4 EVIDENCE".
- For physical origin it also refuses: a freeze record that does not match the model manifest or the plan (exit 7), demo wording in the note, freeze statement or apparatus description (exit 8), any non-finite sample or missing flag inside the analysis window (exit 6), a trial that moves before its marked release or shows no motion within 0.15 s of it (exit 9), a primary role other than heldout (exit 10), and sensor units other than m or a missing equilibrium declaration (exit 11).
- All 60 frozen checkpoints must equal the hashes in `results/run_manifest.json` (exit 4).
- Held-out trials only for the primary result. The horizon is set per role, so development trials never change it. `--include-dev` adds development tables.
- Zero-shot. Nothing is fitted on rig data. The rig is mapped onto a wall, m1, m2, wall chain with clamped wall nodes. Length is scaled so the release displacement becomes 0.55 and time by sqrt(mean mass / `k_nominal_N_per_m`). The frozen models see only the mean mass and `k_nominal`. Optional `k_wall_N_per_m` and `k_coupling_N_per_m` feed only the nominal linear baseline, so unequal springs and unequal masses reach the models only as a mismatch the models cannot represent.
- Compared with persistence (hold the release position) and an undamped linear model built from the nominal stiffness and masses. The primary test is M2 against M0 per regime, two-sided sign-flip over condition means (exact up to 22 conditions, Monte Carlo with a stated seed above that), Holm over the four regimes. The report says which side is better (`candidate_significantly_better`, `reference_significantly_better`).
- The report carries the manifest hash, a digest of all trial hashes, the effective horizon and the number of unusable trials left out, so a reviewer can tie it to the files.

What it cannot do: tell a relabelled synthetic set from measured data. Only the raw recordings and the signed attestation establish physical origin. The report warns when tracking confidence is exactly 1 and the missing flag exactly 0 in every trial.

Unequal masses, unequal springs and friction sit outside the frozen training distribution. Large errors are an honest finding about transfer, not a pipeline fault. `tests/test_rig_eval.py` shows that the mapping is exact for one case: an M0 checkpoint with equal masses and equal springs reproduces the analytic linear solution to 3e-8 m. It does not show this for M1 to M4 or for unequal masses.

## 7. What you may claim afterwards

Allowed: "zero-shot evaluation of the frozen models on N measured trials from a self-built two-mass rig, with held-out trials recorded after the freeze according to the operator's timestamps".
Not allowed: any statement that the rig data are official, that it validates the Stuttgart result, or that results transfer to other hardware. Report friction and sensor effects that the models do not include.

The gate stays open until evidence passes the validator, the zero-shot results are written up, and a person other than the rig operator has looked at the setup or the raw video.
