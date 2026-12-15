# Phase 14–15 evidence release

`RESEARCH_EVIDENCE_MANIFEST.json` inventories 447 frozen local artifacts from the independent synthetic Duffing and graph replications. It includes SHA-256 and byte length for every file, source paths relative to the project root, training/evaluation matrix checks, independently recomputed aggregate means and paired p-values, and the limits of verification.

Verify without changing source artifacts:

```bash
python -m e2lab.evidence.release --project . --verify evidence_release/phase14_15_v1/RESEARCH_EVIDENCE_MANIFEST.json
pytest -q tests_evidence_release.py
```

This is an evidence index and consistency check, not an external or physical validation. The Duffing position prediction arrays were not saved in Phase 14, so its position RMSE cannot be recomputed from raw predictions; this release checks its reported record matrix and draw-level aggregates. Graph Phase 15 retains per-trajectory error values, which are checked against the seed-level RMSE values.
