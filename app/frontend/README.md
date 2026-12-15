# PhyScope frontend

Next.js physics studio and scientific workbench for the graph checkpoints. Studio simulations are numerical physics. Model Lab numbers and execution events come from the FastAPI backend.

## Run locally

Start the backend on `127.0.0.1:8012`. The frontend proxies `/api/*` to it. Then:

```bash
cd app/frontend
npm install
npm run dev -- --port 3001
```

Production build and start:

```bash
npm run build
npm run start -- --port 3001
```

The default server-side API destination is `http://127.0.0.1:8012`. Set `PHYSCOPE_API_URL` when building for another backend (the Compose build uses `http://backend:8000`). `NEXT_PUBLIC_API_BASE_URL` is an optional direct browser override and should normally remain unset. If the API address changes, rebuild. Open the app at `http://127.0.0.1:3001` for a fresh manual launch. The currently running rebuilt demo is on `http://127.0.0.1:3002` because an older process occupies 3001.

## Views

- Studio: draggable spring mass and pendulum with independent fixed-step solvers, mass/stiffness/damping/length/gravity controls, motion controls, state readouts, and energy traces. These are local numerical simulations, not trained model evaluations.
- Lab: choose an approved model and split, run inference, inspect the coupled spring-array replay and forces. Predicted cart positions are a schematic mapping of generalized displacement, not spatial spring geometry.
- Evidence dock: completed-run events, checkpoint and dataset hashes, model output, evaluation, and input to reproduce the run.
- Runs: recent backend run IDs stored in this browser and resolved against the API.
- Compare: two executed runs, with a warning when their inputs differ.
- Research: read-only Phase 14 onward study summaries from the API, including condition means, draw counts, paired statistics, limitations, evidence status, and provenance digests. New studies appear when registered by the backend; the frontend has no hardcoded study metrics.
- Learn: guided research story using the currently executed model's values.

The trained model replay maps scalar generalized displacement onto cart positions and renders graph edges as spring-like connections. The apparent Cartesian spacing and coil length are schematic. Pendulum checkpoints do not exist; the pendulum is an independent physics sandbox.

The run request is synchronous in the current API. The loading state lasts until the backend returns its completed evidence; live event streaming and downloadable evidence bundles remain separate backend/product work.
