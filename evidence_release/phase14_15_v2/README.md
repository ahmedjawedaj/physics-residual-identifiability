# Phase 14–15 evidence release, with prediction arrays

`RESEARCH_EVIDENCE_MANIFEST.json` inventories and verifies **628** files: the original Phase 14–15 dataset/checkpoint/result artifacts plus 180 newly exported Phase 14 prediction arrays and their export manifest. Frozen Phase 14 training and evaluation artifacts were not changed.

Every exported array contains predicted and reference states, starting observations, controls, and time step. The export checks the checkpoint and dataset SHA-256, reruns frozen inference, recomputes position and velocity RMSE, and matches the values recorded in Phase 14. `duffing_predictions.py --verify` independently rereads the output arrays and recomputes their metrics without running model inference.

```bash
python -m e2lab.evidence.duffing_predictions --verify
python -m e2lab.evidence.release --project . --verify evidence_release/phase14_15_v2/RESEARCH_EVIDENCE_MANIFEST.json
pytest -q tests_evidence_release.py
```

Scope: local synthetic experiments only. This release does not independently reproduce training, validate on genuine external datasets, or establish physical-system performance.
