# PhyScope local application

The backend serves real approved checkpoints in two separate studies: the original 60 (R0 to R3, M0 to M4) and the Phase 22 gauge study (200 saved M2, M4 and M5 models). The frontend visualizes inference and displays run evidence. Source data, models, and research results remain in the parent project.

## Local development

From `physics-residual-identifiability`:

```bash
python -m pip install numpy scipy torch fastapi uvicorn pydantic
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8012
```

In a separate terminal:

```bash
cd app/frontend
npm install
npm run dev -- --port 3001
```

Open `http://127.0.0.1:3001` after a fresh launch. API health is `http://127.0.0.1:8012/api/health`. Run records are stored under `app/backend/runs` unless `PHYSCOPE_RUNS_DIR` is set. See `backend/README.md` for API contracts. The frontend proxies `/api/*` to the local backend. Set `PHYSCOPE_API_URL` at build time to change the destination.

For a persistent local session on macOS, double-click `app/run_physcope.command` and leave that window open. It starts both services and restarts either if it exits. Press Control-C to stop. Logs are `/tmp/physcope-api-live.log` and `/tmp/physcope-frontend-live.log`. This launcher does not start automatically after logout or reboot.

## Docker Compose

From `physics-residual-identifiability`:

```bash
docker compose -f app/compose.yaml up --build
```

Compose exposes frontend on host port 3001 and API on host port 8011 and stores run artifacts in a named volume. Container execution requires a working Docker daemon.

## v0.4 additions

New views: Proof, Provenance tab, force ribbon, Registry panel, Compare guard and research extras (D1 coverage, official-data summaries, Phase 21 check). Release notes are in `docs/RELEASE_NOTES_v0.4.md`.

New endpoints: `POST /api/runs/stream` (server-sent events), `GET /api/runs/{id}/stream`, `GET /api/registry/runs`, `GET /api/registry/integrity`, `POST /api/registry/rebuild`, `GET /api/research/phase21`, `GET /api/research/official`, `GET /api/research/d1`. Every run carries a reproduction command in the Reproduce tab.

## v0.5 additions: M5 and the gauge study

M5, the gauge-fixed hybrid, now runs live. In the Lab set **Model study** to "Gauge study", then pick a model, a training setting and a data draw. Compare, Runs, evidence bundles, server verification, the fleet audit and the stream monitor all work with it. Release notes: `docs/RELEASE_NOTES_v0.5.md`.

The gauge study never mixes with the original 60. It has its own manifest (`runs/phase22/APP_MODELS.json`), its own data draws and its own audit counts, and Compare refuses to rank a run of one study against the other. Rebuild or check the manifest with:

```bash
python app/scripts/build_gauge_manifest.py --check
```

New endpoints: `GET /api/gauge/models`, `GET /api/gauge/audit`. `POST /api/runs` and `GET /api/monitor/stream` accept ids such as `R1-M5-d301000` (base setting) and `R1-M5-d301000-k10` (k learning rate x10).

### Tests

From `physics-residual-identifiability`:

```bash
python -m pytest tests/                       # backend, golden fixtures, container tree
python app/scripts/make_golden_fixtures.py --check
PHYSCOPE_RUNS_DIR=/tmp/physcope-ui python -m uvicorn app.backend.main:app --port 8012 &
cd app/frontend
npm install                                   # needed once for esbuild and jsdom
npm run lint && npm test                      # tsc and node tests
npm run build
npm run test:ui                               # jsdom UI scenarios against the backend on 8012
```

The jsdom harness stubs the 3D scene and is not a browser test. Run `app/MAC_BROWSER_CHECKLIST.md` for real browser checks.

### Container build

`app/scripts/stage_container_tree.py` stages the whitelisted build context. `docker compose -f app/compose.yaml up --build` builds backend and frontend images from `app/infra/`. The images have not been built in this environment, only the context and the API boot from it were tested.

## Scientific scope

The Studio contains interactive spring and pendulum numerical simulations without learned checkpoints. The Model Lab runs the original synthetic spring-graph checkpoints, identifies checkpoint and dataset hashes, and separates reference and model trajectories. Its cart rig is schematic for scalar generalized coordinates. Other Phase 14 to 18 research studies remain in their experiment folders and are not silently mixed into the original R0 to R3 registry.
