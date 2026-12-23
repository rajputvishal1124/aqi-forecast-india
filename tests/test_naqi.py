import numpy as np
import pandas as pd

from aqi import config, db
from aqi.naqi import compute_naqi, sub_index


def test_sub_index_known_values():
    assert sub_index("pm2_5", 45) == 75          # halfway through Satisfactory (30-60 -> 50-100)
    assert sub_index("pm10", 100) == 100         # PM10 100 = top of Satisfactory
    assert sub_index("co", 1.5) == 75            # CO in mg/m3
    assert sub_index("pm2_5", 10_000) == 500     # capped


def test_band_edges():
    assert config.naqi_band(50) == "Good"
    assert config.naqi_band(50.1) == "Satisfactory"
    assert config.naqi_band(401) == "Severe"


def test_sql_view_matches_python(seeded_db):
    """The SQL view and the Python version must agree - catches bugs in either one."""
    air = db.read_sql("SELECT * FROM fact_air_quality_hourly WHERE city_id = 1", parse_ts=["ts_utc"])
    py = compute_naqi(air).set_index("ts_utc")
    sql = db.read_sql("SELECT ts_utc, naqi, dominant_pollutant FROM v_naqi_hourly WHERE city_id = 1",
                      parse_ts=["ts_utc"]).set_index("ts_utc")
    joined = py.join(sql, rsuffix="_sql", how="inner")
    assert len(joined) == len(py) == len(sql)
    assert np.allclose(joined["naqi"], joined["naqi_sql"])
    assert (joined["dominant_pollutant"] == joined["dominant_pollutant_sql"]).all()


def test_upsert_update_vs_nothing(seeded_db):
    row = dict(city_id=1, ts_utc="2000-01-01 00:00:00", pm2_5=10.0, is_forecast=1, loaded_at="2000-01-01 00:00:00")
    db.upsert("fact_air_quality_hourly", [row], keys=["city_id", "ts_utc"])
    db.upsert("fact_air_quality_hourly", [{**row, "pm2_5": 99.0, "is_forecast": 0}], keys=["city_id", "ts_utc"], update=False)
    v = db.read_sql("SELECT pm2_5 FROM fact_air_quality_hourly WHERE ts_utc = '2000-01-01 00:00:00'")["pm2_5"].iloc[0]
    assert v == 10.0  # DO NOTHING kept the first value
    db.upsert("fact_air_quality_hourly", [{**row, "pm2_5": 99.0, "is_forecast": 0}], keys=["city_id", "ts_utc"])
    v = db.read_sql("SELECT pm2_5 FROM fact_air_quality_hourly WHERE ts_utc = '2000-01-01 00:00:00'")["pm2_5"].iloc[0]
    assert v == 99.0  # DO UPDATE took the revised value
    db.execute("DELETE FROM fact_air_quality_hourly WHERE ts_utc = '2000-01-01 00:00:00'")
