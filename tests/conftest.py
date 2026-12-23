import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from aqi import config, db  # noqa: E402


@pytest.fixture(scope="session")
def seeded_db(tmp_path_factory):
    """A small SQLite database with 20 days of synthetic data for 3 cities."""
    from demo import synth_city

    path = tmp_path_factory.mktemp("db") / "test.db"
    db.get_engine(f"sqlite:///{path}")
    db.init_db()
    rng = np.random.default_rng(1)
    now = db.hour_floor(db.utc_now())
    hours = pd.date_range(now - timedelta(days=20), now, freq="h")
    for city_id in (1, 2, 5):
        air, wx = synth_city(city_id, hours, rng)
        for df, table in ((air, "fact_air_quality_hourly"), (wx, "fact_weather_hourly")):
            df = df.copy()
            df["city_id"] = city_id
            df["is_forecast"] = 0
            df["loaded_at"] = db.utc_now()
            db.upsert(table, df.to_dict("records"), keys=["city_id", "ts_utc"])
    return path
