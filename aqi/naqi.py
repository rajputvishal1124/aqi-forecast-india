"""Python version of the CPCB NAQI calculation.

The pipeline uses the SQL view `v_naqi_hourly`. This file exists so the
tests can check that SQL and Python give the same answer (a cheap way to
catch a bug in either one).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

WINDOWS = {"pm2_5": (24, 16), "pm10": (24, 16), "no2": (24, 16), "so2": (24, 16), "o3": (8, 6), "co": (8, 6)}


def sub_index(pollutant: str, conc: float) -> float:
    if conc is None or np.isnan(conc):
        return np.nan
    rows = [b for b in config.NAQI_BREAKPOINTS if b[0] == pollutant]
    for _p, _band, c_lo, c_hi, i_lo, i_hi, is_top in rows:
        if conc >= c_lo and (conc < c_hi or is_top):
            c = min(conc, c_hi)
            return i_lo + (i_hi - i_lo) * (c - c_lo) / (c_hi - c_lo)
    return np.nan


def compute_naqi(air: pd.DataFrame) -> pd.DataFrame:
    """air: one city, hourly rows with ts_utc + pollutant columns (CO in ug/m3)."""
    air = air.sort_values("ts_utc").reset_index(drop=True)
    subs = pd.DataFrame({"ts_utc": air["ts_utc"]})
    for pol, (win, min_n) in WINDOWS.items():
        series = air[pol].astype(float)
        if pol == "co":
            series = series / 1000.0
        avg = series.rolling(win, min_periods=min_n).mean()
        subs[pol] = [sub_index(pol, v) for v in avg]
    pols = list(WINDOWS)
    vals = subs[pols]
    n_ok = vals.notna().sum(axis=1)
    has_pm = vals[["pm2_5", "pm10"]].notna().any(axis=1)
    out = pd.DataFrame({"ts_utc": subs["ts_utc"]})
    out["naqi"] = vals.max(axis=1, skipna=True)
    out["dominant_pollutant"] = vals.fillna(-1).idxmax(axis=1)
    valid = (n_ok >= 3) & has_pm
    out = out[valid].copy()
    out["naqi_band"] = out["naqi"].map(config.naqi_band)
    return out.reset_index(drop=True)
