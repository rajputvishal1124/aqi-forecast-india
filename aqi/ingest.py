"""Hourly ingestion from Open-Meteo (air quality + weather) into the fact tables.

Why a rolling window: GitHub Actions cron can start late or skip a run, and
Open-Meteo revises recent hours when a new model run comes out. Every run
re-pulls the last 48h and upserts (DO UPDATE), so missed runs heal themselves
and we always keep the latest value.

Usage:
    python -m aqi.ingest                 # normal hourly run
    python -m aqi.ingest --past-days 92  # first-time backfill (Open-Meteo max is 92)
"""
from __future__ import annotations

import argparse
import time

import httpx
import pandas as pd

from . import config, db

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_hourly(url: str, lat: float, lon: float, fields: dict, past_days: int, forecast_days: int) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(fields),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    last_err = None
    for attempt in range(4):  # simple retry with backoff
        try:
            r = httpx.get(url, params=params, timeout=30)
            r.raise_for_status()
            hourly = r.json()["hourly"]
            df = pd.DataFrame(hourly).rename(columns={"time": "ts_utc", **fields})
            df["ts_utc"] = pd.to_datetime(df["ts_utc"])
            for col in fields.values():  # a field can be missing for some regions
                if col not in df.columns:
                    df[col] = None
            return df[["ts_utc", *fields.values()]]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            last_err = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"Open-Meteo request failed after retries: {last_err}")


def to_rows(df: pd.DataFrame, city_id: int, run_id: str, now_hour) -> list[dict]:
    df = df.copy()
    df["city_id"] = city_id
    df["is_forecast"] = (df["ts_utc"] > pd.Timestamp(now_hour)).astype(int)
    df["run_id"] = run_id
    df["loaded_at"] = db.utc_now()
    return df.to_dict("records")


def run(past_days: int = config.INGEST_PAST_DAYS, forecast_days: int = config.INGEST_FORECAST_DAYS) -> dict:
    now_hour = db.hour_floor(db.utc_now())
    summary = {"air_rows": 0, "weather_rows": 0, "failed_cities": []}
    with db.track_run("ingest") as run_ctx:
        for city_id, name, _state, lat, lon in config.CITIES:
            try:
                air = fetch_hourly(AIR_URL, lat, lon, config.AIR_FIELDS, past_days, forecast_days)
                summary["air_rows"] += db.upsert(
                    "fact_air_quality_hourly",
                    to_rows(air, city_id, run_ctx.run_id, now_hour),
                    keys=["city_id", "ts_utc"],
                    update=True,
                )
                wx = fetch_hourly(WEATHER_URL, lat, lon, config.WEATHER_FIELDS, past_days, forecast_days)
                summary["weather_rows"] += db.upsert(
                    "fact_weather_hourly",
                    to_rows(wx, city_id, run_ctx.run_id, now_hour),
                    keys=["city_id", "ts_utc"],
                    update=True,
                )
            except Exception as exc:  # one bad city should not kill the whole run
                summary["failed_cities"].append({"city": name, "error": str(exc)[:300]})
        run_ctx.rows_written = summary["air_rows"] + summary["weather_rows"]
        run_ctx.details = summary
        if len(summary["failed_cities"]) == len(config.CITIES):
            raise RuntimeError("Every city failed - check Open-Meteo / network")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--past-days", type=int, default=config.INGEST_PAST_DAYS)
    p.add_argument("--forecast-days", type=int, default=config.INGEST_FORECAST_DAYS)
    a = p.parse_args()
    print(run(a.past_days, a.forecast_days))
