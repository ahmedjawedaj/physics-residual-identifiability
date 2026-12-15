# External benchmark implementation (pre-Unity)

## What was actually executed

**This is an extension of Cycle 12, not a replacement.** The original `e2lab/` models, R0–R3 datasets, results and reports are preserved unchanged. New code lives under `e2lab/external`.

The environment could not download external files (both GitHub raw and Stuttgart DaRUS DNS failed). We therefore did **not** claim to have trained on official external data.

We generated a **separately implemented NRI-style 2D spring fixture** following the well-documented physical structure of Kipf et al.'s open-source SpringSim. This is not the official NRI sample set, not an official NRI reproduction, and not an independent external dataset. It is a useful end-to-end validation of our new 2D graph architecture and dataset interface.

- **Train/validation/test:** 80/20/20 distinct five-particle trajectories; 79 saved timestamps per trajectory, dt=0.02.
- **Graph:** each trajectory has its own random symmetric spring adjacency, visible to the trained dynamics model. Graph inference is *not* evaluated.
- **Physics:** 2D harmonic spring dynamics, equal masses, no deliberately missing force. Full physics model is correctly specified, so M0 should win.
- **Models:** M0 known-force-only; M1 learned-force-only; M2 known force + learned graph residual.
- **Training:** 260 optimizer updates, validation-only checkpoint selection; 3 optimizer seeds (2026, 11, 22), PyTorch RK4.
- **Holdout:** original 20 N=5 trajectories; additional 24 unseen N=7 spring-network fixtures for a graph-size transfer smoke test.
- **Inference:** separate checkpoint reload; saved predicted and ground-truth trajectories in `reports/heldout_inference.npz`.

Results (three-seed mean; the SD measures optimizer variability, **not** independent-dataset uncertainty):

| Variant | 30-step position RMSE | 30-step velocity RMSE |
|---|---:|---:|
| M0 physics only | 0.00003372 | 0.00002854 |
| M1 pure neural | 0.00017041 | 0.00054951 |
| M2 hybrid | 0.00005257 | 0.00012991 |

True generator spring coefficient: 0.1. M0 estimates approximately 0.09999; M2 estimates approximately 0.07138. The hybrid still predicts well because its flexible residual can compensate for the discrepancy. This echoes the existing E2 identifiability problem but is **not a novel independent dataset result**.

## Train the new 2D benchmark again

From the project root:

```bash
export PYTHONPATH="$PWD"
python -m e2lab.external.cli generate-fixture --out external_bench/data --train 80 --val 20 --test 20
python -m e2lab.external.cli train --data external_bench/data --out external_bench/checkpoints --iterations 260 --seed 2026
python -m e2lab.external.cli infer --data external_bench/data --model external_bench/checkpoints/M2.pt --out external_bench/reports/my_inference.npz --steps 30
pytest -q tests/test_external_benchmark.py
```

## Use actual published external data on a network-enabled computer

### NRI (Kipf et al., MIT code, author-generated spring benchmark)

Official repository: https://github.com/ethanfetaya/NRI

```bash
# Download official files and record SHA256 using our downloader
python -m e2lab.external.download_sources --provider nri --out external_sources/nri
cd external_sources/nri
python generate_dataset.py --simulation springs --num-train 80 --num-valid 20 --num-test 20 --length 1600 --length-test 1600 --sample-freq 20 --n-balls 5 --seed 2026
cd ../..
python -m e2lab.external.cli convert-nri --source external_sources/nri --out external_bench/official_nri --dt 0.02
python -m e2lab.external.cli train --data external_bench/official_nri --out external_bench/official_checkpoints --iterations 260
```

This generates an **actual official-source NRI dataset locally**, then converts it to `[B,T,2,2,N]` tensors without changing the graph topology or pooling splits. The model uses observed graphs; NRI's original graph-inference VAE is a **different problem**. We make no claims of reproducing their paper's reported scores. For paper-level comparison, use the official authors' baseline/training protocol and appropriate preprocessing.

### Stuttgart nonlinear coupled mass–spring–damper (DaRUS DOI:10.18419/DARUS-4768)

Data page: https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-4768

```bash
# Discover published files; downloading the archive is optional (~752 MB)
python -m e2lab.external.download_sources --provider stuttgart --out external_sources/stuttgart
python -m e2lab.external.download_sources --provider stuttgart --out external_sources/stuttgart --download-stuttgart
python -m e2lab.external.stuttgart_inspect "external_sources/stuttgart/Coupled mass-spring-damper system.zip" --out external_sources/stuttgart/archive_inventory.json
```

The published Stuttgart data are noisy **scalar input-output series**, not the full-state graph tensors above. **Do not** label it a drop-in dataset for M2. A separate partially observed state-space / controlled-system benchmark must be designed after seeing real arrays, forcing input u(t), sample rate, and state observability. No Stuttgart training has been executed or claimed.

## Scientific boundary and next research gate

Keep benchmark-specific model adapters separate. Do not concatenate NRI 2D positions, Stuttgart 1D input-output, and R0–R3 scalar mass coordinates as if they were identical states. Before reporting cross-dataset physical-parameter recovery, confirm comparability, units, force laws, observed graph and parameter observability. Then run actual external data, multiple independent sources and a prospective frozen test.
