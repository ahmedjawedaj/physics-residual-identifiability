## Commands for next stages (run on a network-connected workstation)

From this project's root:

```bash
python -m e2lab.external.download_sources --provider nri --out external_sources/nri
cd external_sources/nri
python generate_dataset.py --simulation springs --num-train 80 --num-valid 20 --num-test 20 --length 1600 --length-test 1600 --sample-freq 20 --n-balls 5 --seed 2026
cd ../..
python -m e2lab.external.cli convert-nri --source external_sources/nri --out external_bench/official_nri --dt 0.02
python -m e2lab.external.cli train --data external_bench/official_nri --out external_bench/official_checkpoints --iterations 320 --seed 2026
python -m e2lab.external.cli infer --data external_bench/official_nri --model external_bench/official_checkpoints/M2.pt --out external_bench/reports/official_nri_inference.npz --steps 30

python -m e2lab.external.download_sources --provider stuttgart --out external_sources/stuttgart --download-stuttgart
python -m e2lab.external.stuttgart_inspect 'external_sources/stuttgart/Coupled mass-spring-damper system.zip' --out external_sources/stuttgart/zip_inventory.json
```

On actual external data, re-examine units, timestamps, edge weights, reference dynamics and solver choice rather than assuming metrics from the local fixture will transfer.
