import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import os

from db_broker_client import broker_enabled, broker_exec, broker_query


@dataclass
class TrainControl:
    run_id: str
    state: str
    stop_requested: bool
    pause_requested: bool
    note: str


def _db_path() -> Optional[Path]:
    env = os.environ.get("RUN_DB")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "_system" / "db" / "db.sqlite"


def ensure_train_tables() -> None:
    sql_progress = (
        "CREATE TABLE IF NOT EXISTS TrainProgress ("
        "runId TEXT PRIMARY KEY, "
        "epoch INTEGER, "
        "epochTotal INTEGER, "
        "step INTEGER, "
        "stepTotal INTEGER, "
        "raw TEXT, "
        "updatedAt DATETIME DEFAULT CURRENT_TIMESTAMP"
        ");"
    )
    sql_control = (
        "CREATE TABLE IF NOT EXISTS TrainControl ("
        "runId TEXT PRIMARY KEY, "
        "state TEXT, "
        "stopRequested BOOLEAN DEFAULT 0, "
        "pauseRequested BOOLEAN DEFAULT 0, "
        "note TEXT DEFAULT '', "
        "updatedAt DATETIME DEFAULT CURRENT_TIMESTAMP"
        ");"
    )
    sql_metrics = (
        "CREATE TABLE IF NOT EXISTS TrainMetrics ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "runId TEXT NOT NULL, "
        "epoch INTEGER, "
        "step INTEGER, "
        "loss REAL, "
        "lr REAL, "
        "samplesPerSec REAL, "
        "batchTimeMs REAL, "
        "etaSec REAL, "
        "phase TEXT DEFAULT '', "
        "raw TEXT DEFAULT '', "
        "createdAt DATETIME DEFAULT CURRENT_TIMESTAMP"
        ");"
    )
    if broker_enabled():
        broker_exec("sql_exec", {"sql": sql_progress, "params": []})
        broker_exec("sql_exec", {"sql": sql_control, "params": []})
        broker_exec("sql_exec", {"sql": sql_metrics, "params": []})
        return
    path = _db_path()
    if not path or not path.exists():
        return
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute(sql_progress)
    cur.execute(sql_control)
    cur.execute(sql_metrics)
    conn.commit()
    conn.close()


def upsert_train_control(
    run_id: str,
    *,
    state: Optional[str] = None,
    stop_requested: Optional[bool] = None,
    pause_requested: Optional[bool] = None,
    note: Optional[str] = None,
) -> None:
    ensure_train_tables()
    fields: Dict[str, Any] = {}
    if state is not None:
        fields["state"] = state
    if stop_requested is not None:
        fields["stopRequested"] = 1 if stop_requested else 0
    if pause_requested is not None:
        fields["pauseRequested"] = 1 if pause_requested else 0
    if note is not None:
        fields["note"] = note
    if not fields:
        return

    columns = ", ".join(fields.keys())
    placeholders = ", ".join(["?"] * len(fields))
    updates = ", ".join([f"{k}=excluded.{k}" for k in fields.keys()])
    sql = (
        "INSERT INTO TrainControl (runId, "
        + columns
        + ") VALUES (?, "
        + placeholders
        + ") ON CONFLICT(runId) DO UPDATE SET "
        + updates
        + ", updatedAt=CURRENT_TIMESTAMP;"
    )
    params = [run_id] + list(fields.values())

    if broker_enabled():
        broker_exec("sql_exec", {"sql": sql, "params": params})
        return
    path = _db_path()
    if not path or not path.exists():
        return
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute(sql, params)
    conn.commit()
    conn.close()


def fetch_train_control(run_id: str) -> Optional[TrainControl]:
    ensure_train_tables()
    sql = "SELECT runId, state, stopRequested, pauseRequested, note FROM TrainControl WHERE runId=?;"
    if broker_enabled():
        resp = broker_query("sql_query", {"sql": sql, "params": [run_id]})
        rows = resp.get("data") or []
        if not rows:
            return None
        row = rows[0]
        return TrainControl(
            run_id=row.get("runId") or run_id,
            state=row.get("state") or "",
            stop_requested=bool(row.get("stopRequested")),
            pause_requested=bool(row.get("pauseRequested")),
            note=row.get("note") or "",
        )
    path = _db_path()
    if not path or not path.exists():
        return None
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute(sql, [run_id])
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    return TrainControl(
        run_id=row[0] or run_id,
        state=row[1] or "",
        stop_requested=bool(row[2]),
        pause_requested=bool(row[3]),
        note=row[4] or "",
    )


def insert_train_metrics(
    run_id: str,
    *,
    epoch: Optional[int] = None,
    step: Optional[int] = None,
    loss: Optional[float] = None,
    lr: Optional[float] = None,
    samples_per_sec: Optional[float] = None,
    batch_time_ms: Optional[float] = None,
    eta_sec: Optional[float] = None,
    phase: str = "",
    raw: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_train_tables()
    sql = (
        "INSERT INTO TrainMetrics (runId, epoch, step, loss, lr, samplesPerSec, batchTimeMs, etaSec, phase, raw) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);"
    )
    payload = json.dumps(raw or {}, ensure_ascii=True)
    params = [
        run_id,
        epoch,
        step,
        loss,
        lr,
        samples_per_sec,
        batch_time_ms,
        eta_sec,
        phase,
        payload,
    ]
    if broker_enabled():
        broker_exec("sql_exec", {"sql": sql, "params": params})
        return
    path = _db_path()
    if not path or not path.exists():
        return
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute(sql, params)
    conn.commit()
    conn.close()


def upsert_train_progress(
    run_id: str,
    *,
    epoch: Optional[int] = None,
    epoch_total: Optional[int] = None,
    step: Optional[int] = None,
    step_total: Optional[int] = None,
    raw: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_train_tables()
    sql = (
        "INSERT INTO TrainProgress (runId, epoch, epochTotal, step, stepTotal, raw) "
        "VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(runId) DO UPDATE SET "
        "epoch=excluded.epoch, "
        "epochTotal=excluded.epochTotal, "
        "step=excluded.step, "
        "stepTotal=excluded.stepTotal, "
        "raw=excluded.raw, "
        "updatedAt=CURRENT_TIMESTAMP;"
    )
    payload = json.dumps(raw or {}, ensure_ascii=True)
    params = [run_id, epoch, epoch_total, step, step_total, payload]
    if broker_enabled():
        broker_exec("sql_exec", {"sql": sql, "params": params})
        return
    path = _db_path()
    if not path or not path.exists():
        return
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute(sql, params)
    conn.commit()
    conn.close()
