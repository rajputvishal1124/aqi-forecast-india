"""Score every forecast against what actually happened, once the hour has passed.

We wait SETTLE_HOURS after the target hour because Open-Meteo can still
revise recent hours. Scored rows feed the view v_model_leaderboard.
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd

from . import config, db


def run() -> int:
    with db.track_run("score") as run_ctx:
        latest = db.read_sql("SELECT MAX(ts_utc) AS t FROM v_naqi_hourly WHERE is_forecast = 0")["t"].iloc[0]
        if latest is None:
            return 0
        cutoff = pd.Timestamp(latest).to_pydatetime() - timedelta(hours=config.SETTLE_HOURS)
        todo = db.read_sql(
            """SELECT city_id, issued_at, horizon_h, model_name, target_time, predicted_naqi, predicted_band
               FROM prediction WHERE scored_at IS NULL AND target_time <= :cutoff""",
            {"cutoff": db.fmt_ts(cutoff)},
            parse_ts=["issued_at", "target_time"],
        )
        if todo.empty:
            run_ctx.details = {"scored": 0}
            return 0
        actual = db.read_sql(
            "SELECT city_id, ts_utc AS target_time, naqi AS actual_naqi, naqi_band AS actual_band "
            "FROM v_naqi_hourly WHERE is_forecast = 0 AND ts_utc >= :start AND ts_utc <= :end",
            {"start": db.fmt_ts(todo["target_time"].min()), "end": db.fmt_ts(todo["target_time"].max())},
            parse_ts=["target_time"],
        )
        df = todo.merge(actual, on=["city_id", "target_time"], how="inner")
        now = db.fmt_ts(db.utc_now())
        params = [
            dict(
                a=float(r.actual_naqi), ab=r.actual_band,
                e=abs(float(r.predicted_naqi) - float(r.actual_naqi)),
                hit=int(r.predicted_band == r.actual_band), s=now,
                c=int(r.city_id), i=db.fmt_ts(r.issued_at), h=int(r.horizon_h), m=r.model_name,
            )
            for r in df.itertuples()
        ]
        if params:
            from sqlalchemy import text

            with db.get_engine().begin() as conn:
                conn.execute(
                    text(
                        "UPDATE prediction SET actual_naqi = :a, actual_band = :ab, abs_error = :e, "
                        "band_hit = :hit, scored_at = :s "
                        "WHERE city_id = :c AND issued_at = :i AND horizon_h = :h AND model_name = :m"
                    ),
                    params,
                )
        run_ctx.rows_written = len(params)
        run_ctx.details = {"scored": len(params), "missing_actual": int(len(todo) - len(df))}
    return len(params)


if __name__ == "__main__":
    print(f"scored: {run()}")
    print(db.read_sql("SELECT * FROM v_model_leaderboard ORDER BY horizon_h, live_mae").round(2).to_string())
