"""SQLite store with parameterised, row-limited queries."""

import sqlite3
from collections.abc import Iterable
from pathlib import Path

from triage.data import Dataset

MAX_ROWS = 50
_RANK = "CASE {} WHEN 'ERROR' THEN 2 WHEN 'WARN' THEN 1 ELSE 0 END"


def build_database(path: Path, dataset: Dataset, reviewed: Iterable[dict] = ()) -> None:
    """Write a new database file. The labels are deliberately not stored in it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    frames = [{"run_id": run, "frame": i, "ms": ms}
              for run, values in dataset.frames.items() for i, ms in enumerate(values)]
    tables = {"runs": dataset.runs, "frames": frames, "logs": dataset.logs,
              "incidents": [*dataset.incidents, *reviewed]}
    connection = sqlite3.connect(path)
    connection.executescript(Path(__file__).with_name("schema.sql").read_text("utf-8"))
    for table, rows in tables.items():
        names = ", ".join(rows[0])
        values = ", ".join(f":{name}" for name in rows[0])
        connection.executemany(f"INSERT INTO {table} ({names}) VALUES ({values})", rows)
    connection.commit()
    connection.close()


def connect_read_only(path: Path) -> sqlite3.Connection:
    """Open the database so that SQLite itself refuses every write."""
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def list_runs(connection: sqlite3.Connection, case_id: str, limit: int = MAX_ROWS) -> list[dict]:
    """Return the runs of one case with their number of log events."""
    rows = connection.execute(
        "SELECT run_id, build, driver, hardware, role, latency_ms, throughput_fps,"
        " (SELECT COUNT(*) FROM logs WHERE logs.run_id = runs.run_id) AS log_events"
        " FROM runs WHERE case_id = ? ORDER BY run_id LIMIT ?", (case_id, min(limit, MAX_ROWS)))
    return [dict(row) for row in rows]


def frame_times(connection: sqlite3.Connection, run_id: str) -> list[float]:
    """Return the frame times of one run in milliseconds."""
    query = "SELECT ms FROM frames WHERE run_id = ? ORDER BY frame"
    return [row[0] for row in connection.execute(query, (run_id,))]


def query_logs(
    connection: sqlite3.Connection, case_id: str, run_id: str | None = None,
    min_level: str = "WARN", contains: str | None = None, limit: int = MAX_ROWS,
) -> list[dict]:
    """Return log lines of one case, most severe first, then in order of their ids."""
    rows = connection.execute(
        "SELECT log_id, run_id, ts, service, level, message FROM logs JOIN runs USING (run_id)"
        f" WHERE case_id = :case_id AND {_RANK.format('level')} >= {_RANK.format(':min_level')}"
        " AND (:run_id IS NULL OR run_id = :run_id)"
        " AND (:contains IS NULL OR instr(lower(message), lower(:contains)) > 0)"
        f" ORDER BY {_RANK.format('level')} DESC, log_id LIMIT :limit",
        {"case_id": case_id, "run_id": run_id, "min_level": min_level, "contains": contains,
         "limit": min(limit, MAX_ROWS)})
    return [dict(row) for row in rows]


def incidents(connection: sqlite3.Connection) -> list[dict]:
    """Return all past incidents."""
    return [dict(row) for row in connection.execute("SELECT * FROM incidents ORDER BY incident_id")]


def log_owners(connection: sqlite3.Connection, log_ids: Iterable[str]) -> dict[str, str]:
    """Map each existing log id to the case that owns it; unknown ids are left out."""
    query = "SELECT log_id, case_id FROM logs JOIN runs USING (run_id) WHERE log_id = ?"
    return {row[0]: row[1] for i in log_ids for row in connection.execute(query, (i,))}
