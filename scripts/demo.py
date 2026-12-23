"""Offline demo: fills a local SQLite database with SYNTHETIC data and runs the
whole pipeline end to end (train -> forecasts -> scoring -> advisory -> agent
-> Excel). Use it to try the dashboard without waiting weeks for real data.

    python scripts/demo.py          # writes data/demo.db, models/, reports/
    DATABASE_URL=sqlite:///data/demo.db streamlit run dashboard/app.py

Everything here is fake data and clearly labelled as such in pipeline_run.
The real pipeline is: python -m aqi.ingest -> predict -> score -> advisory.
"""
from __future__ import annotations

import os
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'demo.db'}")
os.environ.setdefault("MODELS_DIR", str(ROOT / "data" / "demo_models"))  # keep fake-data models out of models/

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aqi import advisory, agent, config, db, predict, report_excel, score, train  # noqa: E402
from aqi.features import load_history  # noqa: E402
from aqi.naqi import compute_naqi  # noqa: E402

DAYS = 60
FORECAST_H = 48
REPLAY_DAYS = 5
BASE_PM25 = {1: 150, 2: 60, 3: 90, 4: 40, 5: 35, 6: 50, 7: 55, 8: 70, 9: 120, 10: 130}


def synth_city(city_id: int, hours: pd.DatetimeIndex, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(hours)
    ist_hour = ((hours.hour + 5.5) % 24).to_numpy()
    day = np.arange(n) / 24
    # weather
    temp = 22 + 7 * np.sin(2 * np.pi * (ist_hour - 9) / 24) + rng.normal(0, 1, n)
    blh = np.clip(250 + 1200 * np.clip(np.sin(np.pi * (ist_hour - 7) / 12), 0, None) + rng.normal(0, 80, n), 80, None)
    wind = np.empty(n)
    wind[0] = 8
    for t in range(1, n):
        wind[t] = max(0.5, 0.9 * wind[t - 1] + 0.1 * 8 + rng.normal(0, 1.2))
    wind_dir = (270 + np.cumsum(rng.normal(0, 8, n))) % 360
    rain = np.where(rng.random(n) < 0.01, rng.gamma(2, 3, n), 0.0)
    rain = pd.Series(rain).rolling(4, min_periods=1).mean().to_numpy()
    humidity = np.clip(60 - 1.5 * (temp - 22) + rng.normal(0, 5, n) + 20 * (rain > 0), 10, 100)
    pressure = 1012 + 3 * np.sin(2 * np.pi * day / 5) + rng.normal(0, 0.5, n)

    # pollution = base x trapping (low BLH) x dilution (wind) x washout (rain) x slow wave x noise
    log_noise = np.empty(n)
    log_noise[0] = 0
    for t in range(1, n):
        log_noise[t] = 0.97 * log_noise[t - 1] + rng.normal(0, 0.05)
    wave = 1 + 0.35 * np.sin(2 * np.pi * day / 5 + city_id)
    washout = np.exp(-0.15 * pd.Series(rain).rolling(12, min_periods=1).sum().to_numpy())
    pm25 = (BASE_PM25[city_id] * (800 / blh) ** 0.45 * (8 / (wind + 3)) ** 0.4 * washout * wave * np.exp(log_noise))
    rush = 1 + 0.5 * (np.exp(-((ist_hour - 9) ** 2) / 4) + np.exp(-((ist_hour - 20) ** 2) / 6))
    air = pd.DataFrame({
        "ts_utc": hours,
        "pm2_5": pm25,
        "pm10": pm25 * 1.7 * np.exp(rng.normal(0, 0.08, n)),
        "no2": (15 + 0.25 * pm25) * rush,
        "so2": 8 + 0.05 * pm25 + rng.gamma(2, 2, n),
        "o3": np.clip(30 + 70 * np.clip(np.sin(np.pi * (ist_hour - 8) / 10), 0, None) - 0.1 * pm25, 2, None),
        "co": 500 + 8 * pm25 * rush,
    })
    air["us_aqi"] = None
    wx = pd.DataFrame({
        "ts_utc": hours, "temperature_c": temp, "humidity_pct": humidity, "wind_speed_kmh": wind,
        "wind_dir_deg": wind_dir, "precipitation_mm": rain, "pressure_hpa": pressure, "boundary_layer_m": blh,
    })
    return air, wx


def main():
    db_path = Path(os.environ["DATABASE_URL"].replace("sqlite:///", ""))
    if db_path.exists():
        db_path.unlink()
    db.init_db()
    rng = np.random.default_rng(7)
    now_hour = db.hour_floor(db.utc_now())
    hours = pd.date_range(now_hour - timedelta(days=DAYS), now_hour + timedelta(hours=FORECAST_H), freq="h")

    truth_naqi = {}
    with db.track_run("demo_seed") as r:
        r.details = {"note": "SYNTHETIC demo data - not real measurements"}
        for city_id, *_ in config.CITIES:
            air, wx = synth_city(city_id, hours, rng)
            truth_naqi[city_id] = compute_naqi(air).set_index("ts_utc")["naqi"]
            for df, table in ((air, "fact_air_quality_hourly"), (wx, "fact_weather_hourly")):
                df = df.copy()
                df["city_id"] = city_id
                df["is_forecast"] = (df["ts_utc"] > pd.Timestamp(now_hour)).astype(int)
                df["run_id"] = r.run_id
                df["loaded_at"] = db.utc_now()
                r.rows_written += db.upsert(table, df.to_dict("records"), keys=["city_id", "ts_utc"])
    print("1/6 synthetic data loaded")

    replay_start = now_hour - timedelta(days=REPLAY_DAYS)
    history = load_history(end=replay_start)  # train ONLY on data before the replay window
    for h in config.HORIZONS:
        res = train.train_horizon(h, history)
        print(f"\n=== {h}h ahead, cross-validation ({res['rows']} rows) ===")
        print(pd.DataFrame(res["summary"]).T.round(2).sort_values("mae").to_string())
        print(f"champion: {res['champion']}  beats best baseline: {res['champion_beats_baseline']}")
    print("\n2/6 models trained")

    issue = replay_start
    cams_rows = []
    while issue <= now_hour:
        predict.run(issued_at=issue)
        for city_id, *_ in config.CITIES:  # simulated CAMS forecast = truth + error that grows with lead time
            for h in config.HORIZONS:
                tgt = pd.Timestamp(issue + timedelta(hours=h))
                if tgt in truth_naqi[city_id].index:
                    v = float(truth_naqi[city_id][tgt] * np.exp(rng.normal(0.05, 0.10 + 0.006 * h)))
                    v = min(500.0, v)
                    cams_rows.append(dict(city_id=city_id, issued_at=issue, target_time=tgt, horizon_h=h,
                                          model_name="cams_api", model_version="demo-synthetic",
                                          predicted_naqi=v, predicted_band=config.naqi_band(v), run_id="demo-synthetic"))
        issue += timedelta(hours=3)
    db.upsert("prediction", cams_rows, keys=["city_id", "issued_at", "horizon_h", "model_name"], update=False)
    print("3/6 forecasts replayed over the last", REPLAY_DAYS, "days")

    # demo: score everything whose target hour has passed (no 24h settle wait on fake data)
    config.SETTLE_HOURS = 0
    score.run()
    print(db.read_sql("SELECT * FROM v_model_leaderboard ORDER BY horizon_h, live_mae").round(2).to_string())
    print("4/6 forecasts scored")

    advisory.run()
    print("5/6 advisories written (LLM if LLM_API_KEY is set, else number-checked template)")
    agent.run("watchdog")
    path = report_excel.run()
    print(f"6/6 Excel report: {path}")


if __name__ == "__main__":
    main()
