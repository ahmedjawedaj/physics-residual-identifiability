# Stuttgart split mapping: confirmation sheet

Date prepared: 9 December 2026. Gate: D3 (second official benchmark). This sheet records the automated checks and subsequent project-team confirmation.

## What was checked by machine

Script: `scripts/verify_stuttgart_split.py`. Output: `docs/STUTTGART_SPLIT_VERIFICATION.json` (all checks pass). It reads only the official ZIP (788,165,923 bytes, MD5 04949dfadc2bd01a404223ca93e7d789 as recorded in the dataset card) and `split_plan.json`.

| Check | Result |
|:--|:--|
| Plan equals the dataset authors' own `split_filenames` in `processed/config.json` (train 120, validation 20, test 60) | Equal |
| Plan equals the contents of the authors' `processed/train`, `validation`, `test` folders | Equal |
| The 200 in-distribution runs are split with no overlap and cover all 200 | Yes |
| Ten OOD groups of 50 each equal the authors' `split_filenames.test` in their own folder | Equal for all ten |
| Group number follows the input amplitude in the folder name (group 01 is u max 0.5, group 10 is u max 5.0) | Yes |
| Any processed CSV with identical content in two splits | None (712 processed files) |
| Arrays in the imported `.npz` files against the source CSV (first, middle and last run of five sets) and their SHA-256 against `provenance.json` | Match |

Counts also agree with the public record text (DaRUS 4768, read through the B2FIND mirror because DaRUS blocks automated fetching): training 120 runs of length 7500, validation 20, test 60, and ten OOD sets of 50 runs of length 6000. The mirror text says "10 times 3000 data points" for the OOD total, which does not equal 50 times 6000 times 10. That looks like a typo in the record and does not affect the split.

## Points considered in the team review

1. Is "the authors' own folders and config.json" the split you want to call official? The machine check shows our mapping equals it. It cannot decide that the authors' choice is the right benchmark protocol.
2. OOD label. Only the input amplitude changes across the ten groups. The in-distribution runs use u max 1.5. Group 03 has the same range (u max 1.5, shorter runs of 1200 steps against 1500). Groups 01 and 02 are narrower and groups 04 to 10 are wider. If the report says "out-of-distribution macro ranking", it averages over groups that are not all out of range. The label is a judgement call, and the dataset card should say so if you keep it.
3. Whether the report wording "official Stuttgart" is acceptable, given no upstream test score exists to compare against and the physics term is a hypothesised model for a system with no clean states.

## Sign-off

| Item | Name | Date | Decision |
|:--|:--|:--|:--|
| Stuttgart benchmark and split mapping | Ahmed Jawed, Imran Saeed, Khadija Binte Saeed | 2026-12-22 | All three confirmed, as reported by Ahmed Jawed. |
| Terminology | Project team | 2026-12-22 | Shifted-input groups are reported, since group 03 matches the training range. |

The reported sign-off is internal to the project team. It does not establish independent reproduction or an official upstream benchmark score.
