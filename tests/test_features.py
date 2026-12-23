import numpy as np
import pandas as pd

from aqi.features import build_frame, feature_columns, load_history
from aqi.train import time_folds


def test_no_future_leakage(seeded_db):
    """Changing data AFTER hour t must not change any feature at hour t."""
    hist = load_history()
    frame = build_frame(6, hist)
    t = frame["issued_at"].sort_values().unique()[-60]
    future = hist["ts_utc"] > t
    hist2 = hist.copy()
    num = hist2.select_dtypes("number").columns.drop("city_id")
    hist2.loc[future, num] = hist2.loc[future, num] * 3 + 100
    frame2 = build_frame(6, hist2)
    cols = feature_columns(frame) + ["base_persistence", "base_same_hour_yesterday"]
    a = frame[frame["issued_at"] == t].sort_values("city_id")[cols].to_numpy(float)
    b = frame2[frame2["issued_at"] == t].sort_values("city_id")[cols].to_numpy(float)
    assert np.allclose(a, b, equal_nan=True)


def test_target_is_h_hours_ahead(seeded_db):
    hist = load_history()
    frame = build_frame(24, hist)
    row = frame.dropna(subset=["y"]).iloc[100]
    actual = hist[(hist["city_id"] == row["city_id"]) & (hist["ts_utc"] == row["target_time"])]["naqi"].iloc[0]
    assert np.isclose(row["y"], actual)
    assert row["target_time"] - row["issued_at"] == pd.Timedelta(hours=24)


def test_time_folds_never_look_back(seeded_db):
    frame = build_frame(6, load_history()).dropna(subset=["y"]).reset_index(drop=True)
    for tr, te in time_folds(frame, horizon=6):
        last_train, first_test = frame.loc[tr, "issued_at"].max(), frame.loc[te, "issued_at"].min()
        # gap: newest training target (last_train + 6h) must be before the test period starts
        assert last_train + pd.Timedelta(hours=6) <= first_test
