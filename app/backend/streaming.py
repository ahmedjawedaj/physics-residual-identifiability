"""Server-sent events for PhyScope runs, and the registry endpoints.

GET  /api/runs/{id}/stream      replays the stored event log, resumable with Last-Event-ID or ?after=N
POST /api/runs/stream           executes a run and streams each pipeline event as it happens
GET  /api/registry/runs         durable index, filter and keyset pagination
GET  /api/registry/integrity    compare the index with the files on disk
POST /api/registry/rebuild      re-index from the files
"""
import json
import queue
import threading

from fastapi import HTTPException, Header, Query
from fastapi.responses import StreamingResponse

from . import registry

HEARTBEAT_SECONDS = 1.0


def sse(event: str, data: dict, event_id: int | None = None) -> str:
    lines = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append("data: " + json.dumps(data, separators=(",", ":"), allow_nan=False))
    return "\n".join(lines) + "\n\n"


class Sink(list):
    """A list that also forwards every appended event to a queue."""

    def __init__(self, q: queue.Queue):
        super().__init__()
        self.q = q

    def append(self, item):
        super().append(item)
        self.q.put(("progress", item))


def attach(app, m) -> None:
    """Register routes. `m` is the main module, so tests that monkeypatch m.RUNS are honoured."""

    def conn():
        return registry.connect(m.RUNS)

    @app.get("/api/runs/{run_id}/stream")
    def replay(run_id: str, after: int = Query(0, ge=0), last_event_id: str | None = Header(default=None)):
        record = m.stored(run_id)
        start = after
        if last_event_id is not None:
            try:
                start = max(start, int(last_event_id))
            except ValueError:
                raise HTTPException(400, "Last-Event-ID must be an integer event sequence") from None
        events = [e for e in record["events"] if e["sequence"] > start]

        def gen():
            for e in events:
                yield sse("progress", e, e["sequence"])
            yield sse("done", {"run_id": run_id, "record_sha256": record.get("record_sha256"), "events_sent": len(events)})
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/api/runs/stream")
    def run_stream(request: m.RunRequest):
        q: queue.Queue = queue.Queue()
        box: dict = {}

        def work():
            try:
                box["result"] = m.execute(request, Sink(q))
                q.put(("finished", None))
            except HTTPException as exc:
                q.put(("error", {"status": exc.status_code, "detail": exc.detail}))
            except Exception as exc:  # noqa: BLE001 - surfaced to the client as an error event, never swallowed
                q.put(("error", {"status": 500, "detail": f"{type(exc).__name__}: {exc}"}))

        t = threading.Thread(target=work, daemon=True)
        t.start()

        def gen():
            while True:
                try:
                    kind, payload = q.get(timeout=HEARTBEAT_SECONDS)
                except queue.Empty:
                    if not t.is_alive():
                        yield sse("error", {"status": 500, "detail": "worker stopped without a result"})
                        return
                    yield ": keep-alive\n\n"
                    continue
                if kind == "progress":
                    yield sse("progress", payload, payload["sequence"])
                elif kind == "finished":
                    r = box["result"]
                    yield sse("result", {"run_id": r["run_id"], "record_sha256": r["record_sha256"], "metrics": r["metrics"]})
                    return
                else:
                    yield sse("error", payload)
                    return
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/api/registry/runs")
    def registry_runs(regime: str | None = None, model_id: str | None = None, status: str | None = None,
                      limit: int = Query(50, ge=1, le=200), cursor: str | None = None):
        c = conn()
        try:
            return registry.list_runs(c, regime, model_id, status, limit, cursor)
        except registry.RegistryError as exc:
            raise HTTPException(400, str(exc)) from None
        finally:
            c.close()

    @app.get("/api/registry/integrity")
    def registry_integrity():
        c = conn()
        try:
            return registry.integrity(c, m.RUNS, m.seal)
        finally:
            c.close()

    @app.post("/api/registry/rebuild")
    def registry_rebuild():
        c = conn()
        try:
            return registry.rebuild(c, m.RUNS, m.seal)
        finally:
            c.close()
