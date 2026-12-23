# PhyScope API

## Research evidence registry

`GET /api/research/studies` lists the five allowlisted Phase 14–18 studies. `GET /api/research/studies/{phase14|phase15|phase16|phase17|phase18}` returns the frozen analysis by condition, including draw means, paired differences, wins, and exact p-values. Each record identifies its local synthetic source, limitations, protocol/analysis SHA-256, and available evidence manifest hash. A manifest being present is labeled `manifest_recorded_not_reverified_at_request`; this endpoint does not rerun the full verifier. Phase 16 currently has only a data audit, so it reports `no_full_manifest`.

Launch from the `physics-residual-identifiability` root:

```bash
uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
```

Requires the project's PyTorch, NumPy and SciPy stack plus FastAPI >=0.115, Pydantic >=2, Uvicorn >=0.30, and HTTPX for API tests. Open `/docs` for the generated schema. Local frontend CORS origins are `localhost:3000` and `127.0.0.1:3000`.

`POST /api/runs` accepts an approved model ID such as `R2-M2-s11`, a regime, a saved split (`test`, `ood_energy`, `ood_size`, `ood_topology`), a sample index, and a horizon of 1–200 steps. A synchronous response contains the actual model trajectory, independently recomputed DOP853 reference, edgewise known and learned forces, metrics, checkpoint and dataset digests, and structured run events. For example:

```json
{"regime":"R2","model_id":"R2-M2-s11","split":"test","sample_index":0,"horizon":50}
```

Gauge study ids look like `R1-M5-d301000` or `R1-M5-d301000-k10`: regime, method (M2, M4, M5), data draw, and `-k10` for the k learning rate x10 setting (M2 and M5 only). `GET /api/gauge/models` lists the 200 models and `GET /api/gauge/audit` runs the label-free audit on them. They use the splits of their own draw (`runs/phase21/draws`), checked against `runs/phase22/APP_MODELS.json`. M5 weights have the same tensor names as M2, so they are always loaded through `e2lab.phase22_gauge.build` and then checked against the stored fitted k and residual slope. Do not load them with `GraphDynamics("M2")`: it raises no error and gives the wrong forces. If the gauge manifest is missing or edited, only the gauge study stops (503 or 409) and the original 60 keep working.

The API does not load arbitrary model paths or accept uploaded checkpoints. The 60 original M0–M4, R0–R3, three-seed checkpoints are allowlisted. Each completed run is saved under `app/backend/runs`; override with `PHYSCOPE_RUNS_DIR` for deployment. Saved runs can be retrieved at `GET /api/runs/{run_id}` and via its `/trajectory`, `/metrics`, `/events`, and `/artifacts` endpoints. `GET /api/models`, `/api/regimes`, `/api/runs`, and `/api/health` support discovery.

The original scalar-coordinate model treats masses as generalized one-dimensional coordinates. The frontend should render it as such rather than representing the system as a spatial 3D spring solver. R3 has an effective linear coefficient `k + delta_k = 1.30`; the API reports a fitted `k` but does not compare it to 1.0 as a recovery metric. Position RMSE and velocity RMSE have distinct units.

Historical checkpoints and datasets are read-only. This initial API does not launch training or expose job management, authentication, distributed queues, or SSE streaming. Run completion is synchronous; the UI can display the returned stage events after the response.
