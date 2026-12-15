# PhyScope local application

The backend serves real approved R0–R3, M0–M4 checkpoints. The frontend visualizes inference and displays run evidence. Source data, models, and research results remain in the parent project.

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

For a persistent local session on this Mac, open `app/run_physcope.command` in Terminal and leave that window open. It starts both services and restarts either if it exits. Press Control-C to stop; logs are `/tmp/physcope-api-live.log` and `/tmp/physcope-frontend-live.log`. This launcher does not start automatically after logout or reboot.

## Docker Compose

From `physics-residual-identifiability`:

```bash
docker compose -f app/compose.yaml up --build
```

Compose exposes frontend on host port 3001 and API on host port 8011 and stores run artifacts in a named volume. Its configuration has been validated. Container execution still requires a working Docker daemon; the Docker.app bundle on this machine currently reports `kLSNoExecutableErr` when opened.

## v0.4 additions

New views: Proof, Provenance tab, force ribbon, Registry panel, Compare guard and research extras (D1 coverage, official-data summaries, Phase 21 check). Release notes are in `docs/RELEASE_NOTES_v0.4.md`. Gate status is in `docs/GATE_LEDGER_2026-12-08.md`.

New endpoints: `POST /api/runs/stream` (server-sent events), `GET /api/runs/{id}/stream`, `GET /api/registry/runs`, `GET /api/registry/integrity`, `POST /api/registry/rebuild`, `GET /api/research/phase21`, `GET /api/research/official`, `GET /api/research/d1`. Every run carries a reproduction command in the Reproduce tab.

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

The jsdom harness stubs the 3D scene and is not a browser test. Run `app/MAC_BROWSER_CHECKLIST.md` on the Mac for real browser checks.

### Container build

`app/scripts/stage_container_tree.py` stages the whitelisted build context. `docker compose -f app/compose.yaml up --build` builds backend and frontend images from `app/infra/`. The images have not been built in this environment, only the context and the API boot from it were tested.

## Scientific scope

The Studio contains interactive spring and pendulum numerical simulations without learned checkpoints. The Model Lab runs the original synthetic spring-graph checkpoints, identifies checkpoint and dataset hashes, and separates reference and model trajectories. Its cart rig is schematic for scalar generalized coordinates. Other Phase 14–18 research studies remain in their experiment folders and are not silently mixed into the original R0–R3 registry.
