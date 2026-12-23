-- =====================================================================
-- AQI Forecasting Pipeline - schema
-- Works on PostgreSQL (production) and SQLite (local demo / tests).
-- Rules that keep it portable:
--   * no auto-increment columns (keys are natural keys or UUIDs from Python)
--   * all timestamps are UTC, stored as TIMESTAMP 'YYYY-MM-DD HH:MM:SS'
--   * JSON is stored as TEXT
-- =====================================================================

-- 1. Cities we track (dimension table)
CREATE TABLE IF NOT EXISTS dim_city (
    city_id     INTEGER PRIMARY KEY,
    city_name   TEXT    NOT NULL UNIQUE,
    state       TEXT    NOT NULL,
    latitude    DOUBLE PRECISION NOT NULL,
    longitude   DOUBLE PRECISION NOT NULL,
    is_active   INTEGER NOT NULL DEFAULT 1
);

-- 2. Hourly pollutant values (fact table). One row per city per hour.
--    is_forecast = 1 while the hour is still in the future; the row is
--    overwritten (upsert) on later runs until the hour has passed.
CREATE TABLE IF NOT EXISTS fact_air_quality_hourly (
    city_id     INTEGER   NOT NULL REFERENCES dim_city(city_id),
    ts_utc      TIMESTAMP NOT NULL,
    pm2_5       DOUBLE PRECISION,   -- ug/m3
    pm10        DOUBLE PRECISION,   -- ug/m3
    no2         DOUBLE PRECISION,   -- ug/m3
    so2         DOUBLE PRECISION,   -- ug/m3
    o3          DOUBLE PRECISION,   -- ug/m3
    co          DOUBLE PRECISION,   -- ug/m3 (Open-Meteo unit; converted to mg/m3 for NAQI)
    us_aqi      DOUBLE PRECISION,   -- kept only for comparison, not used as target
    is_forecast INTEGER   NOT NULL DEFAULT 0,
    run_id      TEXT,
    loaded_at   TIMESTAMP NOT NULL,
    PRIMARY KEY (city_id, ts_utc)
);

-- 3. Hourly weather (fact table)
CREATE TABLE IF NOT EXISTS fact_weather_hourly (
    city_id             INTEGER   NOT NULL REFERENCES dim_city(city_id),
    ts_utc              TIMESTAMP NOT NULL,
    temperature_c       DOUBLE PRECISION,
    humidity_pct        DOUBLE PRECISION,
    wind_speed_kmh      DOUBLE PRECISION,
    wind_dir_deg        DOUBLE PRECISION,
    precipitation_mm    DOUBLE PRECISION,
    pressure_hpa        DOUBLE PRECISION,
    boundary_layer_m    DOUBLE PRECISION,  -- low = pollution gets trapped
    is_forecast         INTEGER   NOT NULL DEFAULT 0,
    run_id              TEXT,
    loaded_at           TIMESTAMP NOT NULL,
    PRIMARY KEY (city_id, ts_utc)
);

-- 4. One row per pipeline job run (ingest / train / predict / score / advisory / agent)
CREATE TABLE IF NOT EXISTS pipeline_run (
    run_id        TEXT PRIMARY KEY,
    job_name      TEXT      NOT NULL,
    status        TEXT      NOT NULL,      -- running / success / failed / retrain_requested
    started_at    TIMESTAMP NOT NULL,
    finished_at   TIMESTAMP,
    rows_written  INTEGER   DEFAULT 0,
    details       TEXT                     -- JSON: errors, agent trace, notes
);

-- 5. Every trained model, with its cross-validation scores
CREATE TABLE IF NOT EXISTS model_registry (
    model_version   TEXT PRIMARY KEY,        -- e.g. lightgbm_h6_20261217T0900
    model_name      TEXT      NOT NULL,      -- ridge / random_forest / lightgbm
    horizon_h       INTEGER   NOT NULL,      -- 6 or 24
    trained_at      TIMESTAMP NOT NULL,
    train_rows      INTEGER,
    train_start     TIMESTAMP,
    train_end       TIMESTAMP,
    cv_mae          DOUBLE PRECISION,
    cv_rmse         DOUBLE PRECISION,
    cv_band_hit     DOUBLE PRECISION,
    baseline_mae    DOUBLE PRECISION,        -- best baseline on the same folds
    is_champion     INTEGER   NOT NULL DEFAULT 0,  -- the model used for live forecasts
    artifact_path   TEXT,
    features        TEXT,                    -- JSON list
    metrics         TEXT                     -- JSON: per-fold numbers
);

-- 6. Every forecast ever made (models AND baselines), scored later
CREATE TABLE IF NOT EXISTS prediction (
    city_id        INTEGER   NOT NULL REFERENCES dim_city(city_id),
    issued_at      TIMESTAMP NOT NULL,   -- the hour the forecast was made
    target_time    TIMESTAMP NOT NULL,   -- the hour being forecast
    horizon_h      INTEGER   NOT NULL,
    model_name     TEXT      NOT NULL,   -- persistence / same_hour_yesterday / cams_api / ridge / ...
    model_version  TEXT,
    predicted_naqi DOUBLE PRECISION NOT NULL,
    predicted_band TEXT,
    actual_naqi    DOUBLE PRECISION,     -- filled by score job
    actual_band    TEXT,
    abs_error      DOUBLE PRECISION,
    band_hit       INTEGER,
    scored_at      TIMESTAMP,
    run_id         TEXT,
    PRIMARY KEY (city_id, issued_at, horizon_h, model_name)
);

-- 7. LLM health advisories, with the exact facts they were built from
CREATE TABLE IF NOT EXISTS ai_advisory (
    advisory_id     TEXT PRIMARY KEY,
    city_id         INTEGER   NOT NULL REFERENCES dim_city(city_id),
    issued_at       TIMESTAMP NOT NULL,
    facts_json      TEXT      NOT NULL,   -- the only numbers the LLM was allowed to use
    advisory_text   TEXT      NOT NULL,
    llm_model       TEXT,
    prompt_version  TEXT,
    passed_check    INTEGER   NOT NULL,   -- 1 = every number in the text is in facts_json
    used_fallback   INTEGER   NOT NULL,   -- 1 = LLM failed the check, template was used
    check_details   TEXT,
    run_id          TEXT
);

-- Reference table (not one of the 7 core tables): CPCB NAQI breakpoints.
-- Keeping these as rows (not a giant CASE) makes the NAQI SQL short and testable.
CREATE TABLE IF NOT EXISTS ref_naqi_breakpoint (
    pollutant   TEXT    NOT NULL,
    band        TEXT    NOT NULL,
    c_lo        DOUBLE PRECISION NOT NULL,
    c_hi        DOUBLE PRECISION NOT NULL,
    i_lo        DOUBLE PRECISION NOT NULL,
    i_hi        DOUBLE PRECISION NOT NULL,
    is_top      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (pollutant, band)
);

CREATE INDEX IF NOT EXISTS ix_aq_ts       ON fact_air_quality_hourly (ts_utc);
CREATE INDEX IF NOT EXISTS ix_wx_ts       ON fact_weather_hourly (ts_utc);
CREATE INDEX IF NOT EXISTS ix_pred_target ON prediction (target_time);
CREATE INDEX IF NOT EXISTS ix_pred_score  ON prediction (scored_at);
