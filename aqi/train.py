"""Train and compare models for 6h and 24h ahead.

For each horizon:
  * baselines: persistence, same-hour-yesterday
  * models:    Ridge, Random Forest, LightGBM
  * validation: TimeSeriesSplit only (train on the past, test on the future),
    split on TIMESTAMPS (not rows) so one hour's 10 cities never straddle a
    split, with gap = horizon so training targets never reach into the test window.
The best model by cross-validated MAE becomes the "champion" for live forecasts.

Usage:
    python -m aqi.train                # always train
    python -m aqi.train --if-requested # train only if the agent asked for it
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, db
from .features import build_frame, feature_columns, load_history

N_SPLITS = 5
BASELINES = ["persistence", "same_hour_yesterday"]


def make_models() -> dict:
    return {
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=150, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42),
        ),
        # LightGBM handles missing values itself, no imputer needed
        "lightgbm": LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=42, verbose=-1,
        ),
    }


def score(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    bands_t = [config.naqi_band(v) for v in y_true]
    bands_p = [config.naqi_band(v) for v in y_pred]
    return {
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "band_hit": float(np.mean([a == b for a, b in zip(bands_t, bands_p)])),
        "n": int(len(y_true)),
    }


def time_folds(frame: pd.DataFrame, horizon: int, n_splits: int = N_SPLITS):
    """TimeSeriesSplit on unique hours, then map hours back to rows."""
    hours = np.sort(frame["issued_at"].unique())
    tss = TimeSeriesSplit(n_splits=n_splits, gap=horizon)
    for tr_idx, te_idx in tss.split(hours):
        tr_hours, te_hours = set(hours[tr_idx]), set(hours[te_idx])
        yield (
            frame.index[frame["issued_at"].isin(tr_hours)],
            frame.index[frame["issued_at"].isin(te_hours)],
        )


def train_horizon(horizon: int, history: pd.DataFrame | None = None, save: bool = True) -> dict:
    frame = build_frame(horizon, history)
    # Same rows for every method -> a fair comparison
    data = frame.dropna(subset=["y", "naqi_now", "base_same_hour_yesterday"]).reset_index(drop=True)
    if data["issued_at"].nunique() < 24 * 7:
        raise RuntimeError(f"Need at least 7 days of history to train, have {data['issued_at'].nunique()} hours")
    feats = feature_columns(data)
    X, y = data[feats], data["y"]

    fold_scores: dict[str, list[dict]] = {m: [] for m in [*BASELINES, *make_models()]}
    for tr, te in time_folds(data, horizon):
        for b in BASELINES:
            fold_scores[b].append(score(y.loc[te], data.loc[te, f"base_{b}"]))
        for name, model in make_models().items():
            model.fit(X.loc[tr], y.loc[tr])
            fold_scores[name].append(score(y.loc[te], model.predict(X.loc[te])))

    summary = {
        name: {k: float(np.mean([f[k] for f in folds])) for k in ("mae", "rmse", "band_hit")}
        for name, folds in fold_scores.items()
    }
    best_baseline = min(BASELINES, key=lambda b: summary[b]["mae"])
    model_names = list(make_models())
    champion = min(model_names, key=lambda m: summary[m]["mae"])
    result = {
        "horizon_h": horizon,
        "rows": int(len(data)),
        "summary": summary,
        "best_baseline": best_baseline,
        "champion": champion,
        "champion_beats_baseline": summary[champion]["mae"] < summary[best_baseline]["mae"],
    }

    if save:
        stamp = db.utc_now().strftime("%Y%m%dT%H%M")
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        final = make_models()[champion].fit(X, y)  # refit champion on ALL data
        path = config.MODELS_DIR / f"champion_h{horizon}.joblib"
        joblib.dump({"model": final, "features": feats, "version": f"{champion}_h{horizon}_{stamp}"}, path, compress=3)
        db.execute("UPDATE model_registry SET is_champion = 0 WHERE horizon_h = :h", {"h": horizon})
        rows = []
        for name in model_names:
            s = summary[name]
            rows.append(dict(
                model_version=f"{name}_h{horizon}_{stamp}",
                model_name=name,
                horizon_h=horizon,
                trained_at=db.utc_now(),
                train_rows=len(data),
                train_start=data["issued_at"].min(),
                train_end=data["issued_at"].max(),
                cv_mae=s["mae"],
                cv_rmse=s["rmse"],
                cv_band_hit=s["band_hit"],
                baseline_mae=summary[best_baseline]["mae"],
                is_champion=int(name == champion),
                artifact_path=path.name if name == champion else None,
                features=json.dumps(feats),
                metrics=json.dumps({"folds": fold_scores[name], "baselines": {b: summary[b] for b in BASELINES}}),
            ))
        db.upsert("model_registry", rows, keys=["model_version"])
    return result


def retrain_requested() -> bool:
    df = db.read_sql(
        "SELECT MAX(started_at) AS t FROM pipeline_run WHERE job_name = 'agent_watchdog' AND status = 'retrain_requested'"
    )
    req = df["t"].iloc[0]
    if req is None or pd.isna(req):
        return False
    last = db.read_sql("SELECT MAX(started_at) AS t FROM pipeline_run WHERE job_name = 'train' AND status = 'success'")["t"].iloc[0]
    return last is None or pd.isna(last) or pd.Timestamp(req) > pd.Timestamp(last)


def run(if_requested: bool = False) -> list[dict]:
    if if_requested and not retrain_requested():
        print("No retrain request since last training - skipping.")
        return []
    results = []
    with db.track_run("train") as run_ctx:
        history = load_history()
        for h in config.HORIZONS:
            results.append(train_horizon(h, history))
        run_ctx.rows_written = len(results)
        run_ctx.details = {"results": results}
    for r in results:
        print(f"\n=== {r['horizon_h']}h ahead ({r['rows']} rows) ===")
        print(pd.DataFrame(r["summary"]).T.round(3).sort_values("mae").to_string())
        print(f"champion: {r['champion']}  beats best baseline ({r['best_baseline']}): {r['champion_beats_baseline']}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--if-requested", action="store_true")
    run(p.parse_args().if_requested)
