# PhyScope v0.4 release notes

Date: 8 December 2026. Scope: local application only. These notes make no claim about official, measured or independently reproduced results. See `GATE_LEDGER_2026-12-08.md` for gate status.

## New views and features

- **Compare guard.** Two runs can be ranked only when regime, split, sample, horizon, dataset hash and reference arrays (tolerance 1e-9) all match. A mismatch blocks the comparison and names the difference. Unverified, unsealed or identical runs raise warnings and disable ranking. A matched pair maker builds two runs with identical inputs.
- **Force ribbon.** Under the force chart, a ribbon shows how much of each force comes from the learned residual.
- **Provenance spine.** Each run shows the chain from checkpoint and dataset hashes to the sealed record.
- **Proof mode.** A new Proof view states what each model is allowed to know, how the prediction differs from the reference, and which observations are supported by the run.
- **Research extras.** D1 coverage summary, official-data summaries (NRI official-code data, Stuttgart DaRUS-4768) and a Phase 21 check that recomputes the table sums.
- **Gauge lab (Phase 22).** The Research view shows how fitted k follows its starting value, with the origin and data-weighted hidden stiffness indices, a residual knockout dial, a dose-response table, and the confirmatory and exploratory test tables. Exploratory rows are labelled and fold into a details block.
- **Registry panel.** Lists sealed runs from the SQLite registry, with an integrity check and rebuild.
- **Streaming runs.** The page posts to the streaming endpoint and shows backend events live. It then reloads the sealed record.
- **Accessibility.** Skip link, labelled navigation, tab lists with arrow, Home and End keys.

## Backend

- New endpoints: `POST /api/runs/stream`, `GET /api/runs/{id}/stream`, `GET /api/registry/runs`, `GET /api/registry/integrity`, `POST /api/registry/rebuild`, `GET /api/research/phase21`, `GET /api/research/phase22`, `GET /api/research/phase22/lab`, `GET /api/research/official`, `GET /api/research/d1`.
- Run records are sealed with `record_sha256`. Corrupted records fail `/verify` and `/bundle`.
- The registry migrates its schema and falls back across SQLite journal modes (WAL, DELETE, MEMORY). If all fail it raises `RegistryError`.
- Phase 21 `SHA256SUMS.json` no longer lists itself. The file was regenerated.

## Deployment

- Next.js builds a standalone output. Dockerfiles for backend and frontend are in `app/infra/`. `app/compose.yaml` restarts services unless stopped.
- A whitelist `.dockerignore` keeps the build context small. `app/scripts/stage_container_tree.py` stages that context and `tests/test_physcope_container_tree.py` boots the API from it.
- Docker images were built and booted on a Mac with Docker Desktop (health ok, 60 of 60 checkpoints, run completed). The first build can take several minutes because of the PyTorch download, and the Dockerfile now uses a longer pip timeout with retries. To test beside an existing install, use spare ports with `PHYSCOPE_API_PORT` and `PHYSCOPE_FRONTEND_PORT`.

## Tests added

- Backend: golden fixtures (`tests/test_physcope_golden.py`, 8 tests), container tree (2 tests), Phase 21 sums.
- Backend: `tests/test_physcope_phase22.py` (14 tests: stored hashes, tampered analysis returns 409, knockout at scale 1 equals test RMSE, allowlist, origin blind spot, R3 total stiffness).
- Frontend node tests: sse, compare, ribbon, provenance, proof, parity, research_extras, gauge_lab. 67 tests in total.
- jsdom UI harness: 12 scenarios against the real backend (`npm run test:ui`). This runs the real page in jsdom with the 3D scene stubbed. It is not a browser test.

## Known limits

- No real-browser run was possible. Layout, WebGL and responsive CSS need a check on the Mac using `app/MAC_BROWSER_CHECKLIST.md`.
- After pulling these changes, run `npm install` in `app/frontend` (new dev dependencies esbuild and jsdom), then `npm run build`.
- Checkpoints are the original 60 synthetic ones. The app does not train models or accept uploads.
