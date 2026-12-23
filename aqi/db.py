"""Database helpers: connection, schema setup, idempotent upserts, run logging.

Run `python -m aqi.db init` once to create tables, views and seed data.
"""
from __future__ import annotations

import json
import sys
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Sequence

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from . import config

_ENGINE: Engine | None = None


def get_engine(url: str | None = None) -> Engine:
    """One shared engine. Pass a url to point at a different database (tests)."""
    global _ENGINE
    if url is not None:
        _ENGINE = _make_engine(url)
    if _ENGINE is None:
        _ENGINE = _make_engine(config.DATABASE_URL)
    return _ENGINE


def _make_engine(url: str) -> Engine:
    if url.startswith("sqlite:///"):
        path = url.replace("sqlite:///", "", 1)
        if path and path != ":memory:":
            from pathlib import Path

            Path(path).parent.mkdir(parents=True, exist_ok=True)
    if url.startswith("postgres://"):  # some hosts give this older prefix
        url = url.replace("postgres://", "postgresql://", 1)
    return create_engine(url, future=True, pool_pre_ping=True)


def is_sqlite() -> bool:
    return get_engine().dialect.name == "sqlite"


# ---------------------------------------------------------------- time helpers
def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def fmt_ts(ts) -> str:
    """Every timestamp is stored as a UTC string 'YYYY-MM-DD HH:MM:SS'."""
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def hour_floor(ts: datetime) -> datetime:
    return ts.replace(minute=0, second=0, microsecond=0)


# ---------------------------------------------------------------- schema
def _statements(sql: str) -> list[str]:
    # drop "-- comments" first (they may contain ';'); our SQL has no '--' inside strings
    lines = [ln.split("--", 1)[0].rstrip() for ln in sql.splitlines()]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def init_db() -> None:
    eng = get_engine()
    with eng.begin() as conn:
        for name in ("schema.sql", "views.sql"):
            for stmt in _statements((config.ROOT / "sql" / name).read_text()):
                conn.execute(text(stmt))
    upsert(
        "dim_city",
        [
            dict(city_id=c[0], city_name=c[1], state=c[2], latitude=c[3], longitude=c[4], is_active=1)
            for c in config.CITIES
        ],
        keys=["city_id"],
    )
    upsert(
        "ref_naqi_breakpoint",
        [
            dict(pollutant=p, band=b, c_lo=lo, c_hi=hi, i_lo=ilo, i_hi=ihi, is_top=top)
            for p, b, lo, hi, ilo, ihi, top in config.NAQI_BREAKPOINTS
        ],
        keys=["pollutant", "band"],
    )


# ---------------------------------------------------------------- writes
def upsert(
    table: str,
    rows: Sequence[dict],
    keys: Sequence[str],
    update: bool = True,
    chunk: int = 1000,
) -> int:
    """Idempotent insert.

    update=True  -> ON CONFLICT DO UPDATE (use for data the source revises,
                    e.g. the last 48h of Open-Meteo values)
    update=False -> ON CONFLICT DO NOTHING (use for facts that never change,
                    e.g. a forecast once it has been issued)
    Same syntax on PostgreSQL and SQLite.
    """
    rows = list(rows)
    if not rows:
        return 0
    cols = list(rows[0].keys())
    col_sql = ", ".join(cols)
    val_sql = ", ".join(f":{c}" for c in cols)
    key_sql = ", ".join(keys)
    non_keys = [c for c in cols if c not in keys]
    if update and non_keys:
        action = "DO UPDATE SET " + ", ".join(f"{c} = excluded.{c}" for c in non_keys)
    else:
        action = "DO NOTHING"
    sql = text(f"INSERT INTO {table} ({col_sql}) VALUES ({val_sql}) ON CONFLICT ({key_sql}) {action}")
    with get_engine().begin() as conn:
        for i in range(0, len(rows), chunk):
            conn.execute(sql, [_clean(r) for r in rows[i : i + chunk]])
    return len(rows)


def _clean(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if v is None or (isinstance(v, float) and pd.isna(v)):
            out[k] = None
        elif isinstance(v, (pd.Timestamp, datetime)):
            out[k] = fmt_ts(v)
        elif hasattr(v, "item"):  # numpy scalar -> python
            out[k] = v.item()
        else:
            out[k] = v
    return out


def execute(sql: str, params: dict | None = None) -> None:
    with get_engine().begin() as conn:
        conn.execute(text(sql), params or {})


def read_sql(sql: str, params: dict | None = None, parse_ts: Iterable[str] = ()) -> pd.DataFrame:
    with get_engine().connect() as conn:
        df = pd.read_sql(text(sql), conn, params=params or {})
    for col in parse_ts:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


# ---------------------------------------------------------------- run logging
@dataclass
class RunContext:
    run_id: str
    job_name: str
    rows_written: int = 0
    details: dict = field(default_factory=dict)
    status: str = "success"


@contextmanager
def track_run(job_name: str):
    """Logs every job into pipeline_run: start, finish, rows, errors."""
    run = RunContext(run_id=str(uuid.uuid4()), job_name=job_name)
    upsert(
        "pipeline_run",
        [dict(run_id=run.run_id, job_name=job_name, status="running", started_at=utc_now())],
        keys=["run_id"],
    )
    try:
        yield run
    except Exception as exc:  # log, then re-raise so GitHub Actions shows a red run
        run.status = "failed"
        run.details["error"] = repr(exc)
        run.details["traceback"] = traceback.format_exc()[-2000:]
        raise
    finally:
        execute(
            "UPDATE pipeline_run SET status = :s, finished_at = :f, rows_written = :r, details = :d "
            "WHERE run_id = :id",
            dict(
                s=run.status,
                f=fmt_ts(utc_now()),
                r=run.rows_written,
                d=json.dumps(run.details, default=str)[:20000],
                id=run.run_id,
            ),
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "init":
        init_db()
        print(f"Database ready: {get_engine().url.render_as_string(hide_password=True)}")
    else:
        print("usage: python -m aqi.db init")
