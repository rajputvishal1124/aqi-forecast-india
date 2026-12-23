"""Issue live forecasts for every city, 6h and 24h ahead.

Each run writes one row per (city, horizon, method) into `prediction`:
  * the champion model
  * persistence and same-hour-yesterday baselines
  * cams_api  -> the forecast Open-Meteo/CAMS already gives (the "why not just
                 use the API?" baseline)
Forecasts use ON CONFLICT DO NOTHING: once issued, a forecast never changes.
"""
from __future__ import annotations

from datetime import timedelta

import joblib
import pandas as pd

from . import config, db
from .features import build_frame, load_history


def _cams_forecast(issued_at, horizon: int) -> pd.DataFrame:
    """NAQI computed from CAMS's own future hours, read at issue time."""
    target = issued_at + timedelta(hours=horizon)
    return db.read_sql(
        "SELECT city_id, naqi FROM v_naqi_hourly WHERE ts_utc = :t AND is_forecast = 1",
        {"t": db.fmt_ts(target)},
    )


def run(issued_at=None) -> int:
    """issued_at=None -> live run at the latest observed hour.
    issued_at=<past hour> -> replay: forecast using only data up to that hour
    (used by the demo to build a scoring history; CAMS baseline is live-only)."""
    live = issued_at is None
    with db.track_run("predict") as run_ctx:
        if live:
            latest = db.read_sql("SELECT MAX(ts_utc) AS t FROM v_naqi_hourly WHERE is_forecast = 0")["t"].iloc[0]
            if latest is None:
                raise RuntimeError("No observed data yet - run ingestion first")
        else:
            latest = issued_at
        latest = pd.Timestamp(latest).to_pydatetime()
        history = load_history(start=latest - timedelta(days=4), end=latest)
        rows: list[dict] = []
        for h in config.HORIZONS:
            frame = build_frame(h, history)
            now_rows = frame[(frame["issued_at"] == pd.Timestamp(latest)) & frame["naqi_now"].notna()]
            if now_rows.empty:
                continue

            def add(method: str, version, values):
                for (_, r), v in zip(now_rows.iterrows(), values):
                    if v is None or pd.isna(v):
                        continue
                    v = float(max(0.0, min(500.0, v)))
                    rows.append(dict(
                        city_id=int(r["city_id"]), issued_at=latest, target_time=r["target_time"],
                        horizon_h=h, model_name=method, model_version=version,
                        predicted_naqi=v, predicted_band=config.naqi_band(v), run_id=run_ctx.run_id,
                    ))

            add("persistence", None, now_rows["base_persistence"])
            add("same_hour_yesterday", None, now_rows["base_same_hour_yesterday"])

            if live:
                cams = _cams_forecast(latest, h).set_index("city_id")["naqi"]
                add("cams_api", None, now_rows["city_id"].map(cams))

            art = config.MODELS_DIR / f"champion_h{h}.joblib"
            if art.exists():
                bundle = joblib.load(art)
                preds = bundle["model"].predict(now_rows[bundle["features"]])
                name = bundle["version"].split(f"_h{h}_")[0]
                add(name, bundle["version"], preds)

        run_ctx.rows_written = db.upsert(
            "prediction", rows, keys=["city_id", "issued_at", "horizon_h", "model_name"], update=False
        )
        run_ctx.details = {"issued_at": db.fmt_ts(latest)}
    return run_ctx.rows_written


if __name__ == "__main__":
    print(f"forecast rows written: {run()}")
