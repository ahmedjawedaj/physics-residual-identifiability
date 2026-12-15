# Clean-copy reproduction, 9 December 2026

This is a reproduction from a fresh Python environment and a fresh copy of the tree on the same Linux VM. It is not a different machine and there is no Git checkout yet, so the "clean-machine reproduction" gate stays open. It does show that the results do not depend on leftover state in the working tree.

## Setup

- New virtual environment, CPU PyTorch, packages: numpy 2.2.6, scipy 1.15.3, torch 2.14.1 (cpu), matplotlib 3.10.9, pytest 9.2.0, reportlab 5.1.0, pandas 2.3.3, fastapi 0.162.5, uvicorn 0.54.0, pydantic 2.14.4, httpx 0.29.0.
- Copy of the project tree without agent files, handoff folder, `node_modules`, `.next` and caches. Because the VM disk was nearly full, `external_bench` and `external_sources/stuttgart_official` were linked to the original read-only files (same bytes) instead of copied. `SHA256SUMS.txt` was checked again afterwards and gave the same result as before (552 ok, 26 missing log files, 1 mismatch for `pytest.ini`).

## Results

| Step | Result |
|:--|:--|
| `python -m e2lab.phase22_analysis --root .` (56 s) | `ANALYSIS.json` SHA-256 equals the original (447239d5501ddebf...) |
| `python -m e2lab.phase22_ext_analysis --root .` after deleting the old file | `ANALYSIS_EXT.json` SHA-256 equals the original (3011a2a117ced10f...) |
| `python scripts/build_gauge_lab.py .` after deleting the old file | `GAUGE_LAB.json` SHA-256 equals the original (92f8d1e4076e845b...) |
| `pytest tests` | 134 passed (124 earlier plus 10 rig tests) |
| `pytest tests_*.py` at the root | 117 passed |

## Gaps found and what was done

1. `requirements.txt` did not list the backend test packages (fastapi, uvicorn, pydantic, httpx) or pandas. Added `requirements_app.txt`. A fresh install from `requirements.txt` alone fails at `tests/test_physcope_evidence.py` with `No module named 'fastapi'`.
2. The Phase 22 analysis needs `runs/phase21/draws/*/data/*.npz`. A copy that leaves out nested `data` folders fails with a missing file. Copy the whole tree.
3. Pytest needs a temp folder with free space. On this VM the default one was full, so tests were run with `TMPDIR` and `--basetemp` on `/tmp`.

## Commands

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements_app.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m e2lab.phase22_analysis --root .
python -m e2lab.phase22_ext_analysis --root .
python scripts/build_gauge_lab.py .
python -m pytest tests -q
python -m pytest tests_*.py -q
```

## Retraining check

Three Phase 22 jobs from draw 301003 (ids 05f94da778972e, 70d9b1d1f1dad2, e0586384420d61) were deleted in the clean copy and retrained with `python -m e2lab.phase22_gauge --root . --arm every3 --budget 120 --workers 1 train`, then evaluated. `model.pt` and `eval.json` are byte-identical to the originals for all three. `done.json` differs only in the wall-clock `seconds` field. Same VM and same library versions, so this does not show agreement across machines or library versions.

Not done: the other 2957 training jobs were not rerun. Training commands are in section 7 of `PHASE22_REPORT.md`.
