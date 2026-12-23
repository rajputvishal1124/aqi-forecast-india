"""Feature building for forecasting NAQI h hours ahead.

The one rule: a row issued at hour t may only use data from hour t or
earlier. Every feature below is a lag, a rolling window that ENDS at t, or
calendar info about the target hour (calendars are known in advance).
tests/test_features.py checks this by changing future data and confirming
the features at t do not move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, db

LAGS = [1, 2, 3, 6, 12, 24]
WEATHER_COLS = list(config.WEATHER_FIELDS.values())


def load_history(start=None, end=None) -> pd.DataFrame:
    """Observed hours only (is_forecast = 0): NAQI + pollutants + weather."""
    where = "WHERE n.is_forecast = 0"
    params = {}
    if start is not None:
        where += " AND n.ts_utc >= :start"
        params["start"] = db.fmt_ts(start)
    if end is not None:  # used to replay "what did we know at hour t"
        where += " AND n.ts_utc <= :end"
        params["end"] = db.fmt_ts(end)
    sql = f"""
        SELECT n.city_id, n.ts_utc, n.naqi, a.pm2_5, a.pm10,
               {", ".join("w." + c for c in WEATHER_COLS)}
        FROM v_naqi_hourly n
        JOIN fact_air_quality_hourly a ON a.city_id = n.city_id AND a.ts_utc = n.ts_utc
        LEFT JOIN fact_weather_hourly w ON w.city_id = n.city_id AND w.ts_utc = n.ts_utc
        {where}
    """
    return db.read_sql(sql, params, parse_ts=["ts_utc"])


def _one_city(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    # Make the index a complete hourly range so shift(k) always means k hours.
    df = df.set_index("ts_utc").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full)
    df.index.name = "issued_at"
    y = df["naqi"]

    f = pd.DataFrame(index=df.index)
    f["naqi_now"] = y
    for k in LAGS:
        f[f"naqi_lag_{k}"] = y.shift(k)
    f["naqi_mean_6h"] = y.rolling(6, min_periods=4).mean()
    f["naqi_mean_24h"] = y.rolling(24, min_periods=16).mean()
    f["naqi_std_24h"] = y.rolling(24, min_periods=16).std()
    f["naqi_change_1h"] = y - y.shift(1)
    f["naqi_change_24h"] = y - y.shift(24)
    f["pm2_5_now"] = df["pm2_5"]
    f["pm10_now"] = df["pm10"]
    for c in WEATHER_COLS:
        f[c] = df[c]
    # wind direction is circular (350 deg is next to 10 deg) -> split into x/y parts
    rad = np.deg2rad(df["wind_dir_deg"].astype(float))
    f["wind_u"] = df["wind_speed_kmh"] * np.sin(rad)
    f["wind_v"] = df["wind_speed_kmh"] * np.cos(rad)
    f = f.drop(columns=["wind_dir_deg"])
    f["rain_24h"] = df["precipitation_mm"].rolling(24, min_periods=1).sum()

    target_time = f.index + pd.Timedelta(hours=horizon)
    hour_ist = (target_time.hour + 5.5) % 24  # people's day runs on IST
    f["target_hour_sin"] = np.sin(2 * np.pi * hour_ist / 24)
    f["target_hour_cos"] = np.cos(2 * np.pi * hour_ist / 24)
    f["target_dow"] = target_time.dayofweek
    f["target_month"] = target_time.month

    # Baselines (also only use data known at t)
    f["base_persistence"] = y  # "it will stay as it is now"
    f["base_same_hour_yesterday"] = y.shift(24 - horizon)  # value at target hour minus 24h
    # (for h = 24 this is exactly persistence - worth saying in an interview)

    f["target_time"] = target_time
    f["y"] = y.shift(-horizon)  # the answer; NaN for the newest rows
    return f.reset_index()


def build_frame(horizon: int, history: pd.DataFrame | None = None) -> pd.DataFrame:
    if history is None:
        history = load_history()
    parts = []
    for city_id, g in history.groupby("city_id"):
        part = _one_city(g.drop(columns="city_id"), horizon)
        part.insert(0, "city_id", city_id)
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    for cid, *_ in config.CITIES:  # city as one-hot columns (works for every model type)
        frame[f"city_{cid}"] = (frame["city_id"] == cid).astype(int)
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    skip = {"city_id", "issued_at", "target_time", "y", "base_persistence", "base_same_hour_yesterday"}
    return [c for c in frame.columns if c not in skip]
