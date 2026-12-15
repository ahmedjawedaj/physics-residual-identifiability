"""Durable run registry: a SQLite index over the sealed run JSON files.

The JSON files remain the evidence of record. The index makes listing fast and lets integrity problems
(edited, missing, truncated or unindexed records) be found without opening every file in the UI.
Schema changes are versioned migrations tracked with PRAGMA user_version. A newer database than this code is refused.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

DB_NAME = "registry.sqlite3"

MIGRATIONS: dict[int, list[str]] = {
    1: ["""CREATE TABLE runs (
            run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, regime TEXT NOT NULL, model_id TEXT NOT NULL,
            split TEXT, sample_index INTEGER, horizon INTEGER, status TEXT NOT NULL, record_sha256 TEXT,
            file_sha256 TEXT NOT NULL, bytes INTEGER NOT NULL, indexed_at TEXT NOT NULL)"""],
    2: ["ALTER TABLE runs ADD COLUMN position_rmse REAL",
        "ALTER TABLE runs ADD COLUMN fitted_k REAL",
        "ALTER TABLE runs ADD COLUMN seed INTEGER",
        "CREATE INDEX idx_runs_model ON runs(regime, model_id)",
        "CREATE INDEX idx_runs_created ON runs(created_at, run_id)"],
    3: ["""CREATE TABLE integrity_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, checked_at TEXT NOT NULL, ok INTEGER NOT NULL, summary TEXT NOT NULL)"""],
}
SCHEMA_VERSION = max(MIGRATIONS)


class RegistryError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def migrate(conn: sqlite3.Connection) -> int:
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current > SCHEMA_VERSION:
        raise RegistryError(f"database schema {current} is newer than this code ({SCHEMA_VERSION})")
    for version in range(current + 1, SCHEMA_VERSION + 1):
        conn.execute("BEGIN IMMEDIATE")
        try:
            for statement in MIGRATIONS[version]:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {version}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return SCHEMA_VERSION


def connect(runs_dir: Path) -> sqlite3.Connection:
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / DB_NAME
    last: Exception | None = None
    # WAL first, then plain rollback journal, then an in-memory journal for file systems that cannot lock or sync.
    # Only the environment probe is retried. A real migration error must surface, so migrate() runs after the loop.
    for mode in ("WAL", "DELETE", "MEMORY"):
        conn = sqlite3.connect(path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA journal_mode={mode}")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA user_version").fetchone()
            break
        except sqlite3.OperationalError as exc:
            last = exc
            conn.close()
    else:
        raise RegistryError(f"could not open the run registry at {path}: {last}")
    migrate(conn)
    return conn


def _classify(record: dict, seal: Callable[[dict], str]) -> str:
    if "record_sha256" not in record:
        return "legacy_unsealed"
    return "sealed_ok" if seal(record) == record["record_sha256"] else "seal_failed"


def index_file(conn: sqlite3.Connection, path: Path, seal: Callable[[dict], str]) -> str:
    """Insert or replace the index row for one record file. Returns its status."""
    raw = Path(path).read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    try:
        record = json.loads(raw)
        run_id, regime, model_id = record["run_id"], record["regime"], record["model_id"]
        meta, metrics = record["metadata"], record["metrics"]
    except (ValueError, KeyError, TypeError):
        raise RegistryError(f"unreadable run record: {Path(path).name}") from None
    status = _classify(record, seal)
    events = record.get("events") or []
    created = events[0]["timestamp"] if events else datetime.fromtimestamp(Path(path).stat().st_mtime, timezone.utc).isoformat()
    conn.execute(
        """INSERT INTO runs (run_id, created_at, regime, model_id, split, sample_index, horizon, status, record_sha256, file_sha256,
                             bytes, indexed_at, position_rmse, fitted_k, seed)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(run_id) DO UPDATE SET created_at=excluded.created_at, regime=excluded.regime, model_id=excluded.model_id,
             split=excluded.split, sample_index=excluded.sample_index, horizon=excluded.horizon, status=excluded.status,
             record_sha256=excluded.record_sha256, file_sha256=excluded.file_sha256, bytes=excluded.bytes,
             indexed_at=excluded.indexed_at, position_rmse=excluded.position_rmse, fitted_k=excluded.fitted_k, seed=excluded.seed""",
        (run_id, created, regime, model_id, meta.get("split"), meta.get("sample_index"), meta.get("horizon"), status,
         record.get("record_sha256"), file_sha, len(raw), now(), metrics.get("position_rmse"), metrics.get("fitted_k"), meta.get("seed")))
    return status


def record_files(runs_dir: Path) -> list[Path]:
    return sorted(p for p in Path(runs_dir).glob("*.json") if len(p.stem) == 32)


def rebuild(conn: sqlite3.Connection, runs_dir: Path, seal: Callable[[dict], str]) -> dict:
    """Drop every row and re-index from the files. Unreadable files are counted, not hidden."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DELETE FROM runs")
        counts, unreadable = {}, []
        for p in record_files(runs_dir):
            try:
                s = index_file(conn, p, seal)
                counts[s] = counts.get(s, 0) + 1
            except RegistryError:
                unreadable.append(p.name)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return {"indexed": sum(counts.values()), "by_status": counts, "unreadable_files": unreadable}


def integrity(conn: sqlite3.Connection, runs_dir: Path, seal: Callable[[dict], str]) -> dict:
    """Compare the index with the files on disk."""
    runs_dir = Path(runs_dir)
    problems: list[dict] = []
    indexed = {r["run_id"]: r for r in conn.execute("SELECT * FROM runs")}
    for run_id, row in indexed.items():
        path = runs_dir / f"{run_id}.json"
        if not path.is_file():
            problems.append({"run_id": run_id, "problem": "file_missing"})
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["file_sha256"]:
            problems.append({"run_id": run_id, "problem": "file_changed_since_indexed"})
        try:
            record = json.loads(raw)
        except ValueError:
            problems.append({"run_id": run_id, "problem": "file_not_valid_json"})
            continue
        if _classify(record, seal) == "seal_failed":
            problems.append({"run_id": run_id, "problem": "seal_failed"})
    on_disk = {p.stem for p in record_files(runs_dir)}
    for run_id in sorted(on_disk - set(indexed)):
        problems.append({"run_id": run_id, "problem": "not_indexed"})
    ok = not problems
    conn.execute("INSERT INTO integrity_log (checked_at, ok, summary) VALUES (?,?,?)",
                 (now(), int(ok), json.dumps({"indexed": len(indexed), "on_disk": len(on_disk), "problems": len(problems)})))
    return {"ok": ok, "indexed": len(indexed), "files_on_disk": len(on_disk), "problems": problems,
            "schema_version": conn.execute("PRAGMA user_version").fetchone()[0]}


def list_runs(conn: sqlite3.Connection, regime: str | None = None, model_id: str | None = None, status: str | None = None,
              limit: int = 50, cursor: str | None = None) -> dict:
    limit = max(1, min(int(limit), 200))
    where, args = [], []
    for col, val in (("regime", regime), ("model_id", model_id), ("status", status)):
        if val is not None:
            where.append(f"{col} = ?"); args.append(val)
    if cursor:
        try:
            created, run_id = cursor.split("|", 1)
        except ValueError:
            raise RegistryError("bad cursor") from None
        where.append("(created_at < ? OR (created_at = ? AND run_id < ?))"); args += [created, created, run_id]
    sql = "SELECT * FROM runs" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY created_at DESC, run_id DESC LIMIT ?"
    rows = [dict(r) for r in conn.execute(sql, args + [limit + 1])]
    more = len(rows) > limit
    rows = rows[:limit]
    return {"runs": rows, "next_cursor": f"{rows[-1]['created_at']}|{rows[-1]['run_id']}" if more and rows else None,
            "total": conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]}
