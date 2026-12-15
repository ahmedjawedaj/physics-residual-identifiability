# Stage 3 — scalar input/output research (before Unity)

**Important provenance**: the included dataset is a **new, locally designed synthetic two-mass proxy**. It is **NOT** the University of Stuttgart's published dataset; published data have not been obtained. Only the data *interface* resembles the published dataset (one measured input and one measured output). The physical equations are **not** claimed to match Stuttgart's.

## Reproduce the proxy experiment

From repository root:

```bash
export PYTHONPATH="$PWD"
python -m e2lab.external.stuttgart_proxy --out external_bench/stuttgart_schema_proxy/data
for seed in 11 22 33; do
  python -m e2lab.external.stuttgart_scalar \
    --data external_bench/stuttgart_schema_proxy/data \
    --run external_bench/stuttgart_schema_proxy/runs/seed_${seed} \
    --seed "$seed" --iterations 500
done
python -m e2lab.external.stuttgart_infer \
 --data external_bench/stuttgart_schema_proxy/data \
 --checkpoint external_bench/stuttgart_schema_proxy/runs/seed_11/hybrid.pt \
 --split test --output external_bench/stuttgart_schema_proxy/inference_reloaded.npz
PYTHONPATH=. python -m pytest -q tests/test_stuttgart_scalar_stage3.py
```

## How to use actual Stuttgart data later

1. Download the 751.7 MB ZIP from https://doi.org/10.18419/DARUS-4768 (CC BY 4.0). Verify it matches its published MD5 `04949dfadc2bd01a404223ca93e7d789` (check that this hash still matches current version).
2. Inspect the ZIP and the official processed configuration files using `python -m e2lab.external.stuttgart_inspect path/to/zip`. **Do not guess the raw file structure.** Extract into a controlled working directory.
3. Inspect the actual stored format, sampling interval, input/output normalization, and the original train/validation/test and OOD splits. If needed, add a reader with tests for the actual format; the provided strict importer supports explicitly mapped `.npz` or `.npy` arrays, not every possible archive format.
4. Create a JSON manifest with genuine on-disk file paths, actual array keys, and *documented* sampling interval (see `e2lab/external/stuttgart_import.py` docstring).
5. Run `python -m e2lab.external.stuttgart_import --mapping mapping.json --out external_bench/stuttgart_real/data`. The importer rejects duplicate trajectories across splits and does not fabricate missing clean targets.
6. Train with `python -m e2lab.external.stuttgart_scalar --data external_bench/stuttgart_real/data --run external_bench/stuttgart_real/runs/seed_11 --seed 11 --iterations 500`.
7. Verify the archive's MD5 and write a *separate* provenance attestation before describing the experiments as validated on genuine Stuttgart data. The dataset importer **cannot** verify provenance simply from a source label.

## Scientific limitations

The hybrid has an approximate second-order observed-coordinate prior, not a known correct coupled mechanical model. Its effective stiffness and input coefficient are **not identified physical parameters** of the hidden original masses. Predictive performance on a scalar output should not be presented as proof that spring constants were recovered. Test/ood output observations are withheld until checkpoint selection. The independent training datasets from earlier E2 stages remain separate.
