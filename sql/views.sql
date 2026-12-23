-- =====================================================================
-- Views. Re-created on every `python -m aqi.db init` (DROP + CREATE works
-- the same on PostgreSQL and SQLite). Statements are split on ';'.
-- =====================================================================

-- ---------------------------------------------------------------------
-- v_naqi_hourly : Indian National AQI (CPCB NAQI), computed in SQL.
--
-- How CPCB NAQI works (and what this query does, step by step):
--   1. roll   -> averaging window per pollutant: 24h for PM2.5, PM10, NO2,
--                SO2; 8h for O3 and CO. A window needs enough hours
--                (16 of 24, 6 of 8) or that pollutant is skipped.
--   2. long   -> turn 6 columns into 6 rows (one per pollutant) so we can
--                join the breakpoint table once instead of 6 CASE blocks.
--   3. sub    -> sub-index per pollutant = straight-line interpolation
--                inside its breakpoint range.
--   4. ranked -> NAQI = the WORST (highest) sub-index; that pollutant is
--                the "dominant pollutant". CPCB needs >= 3 pollutants and
--                at least one of PM2.5 / PM10.
-- Assumes hourly rows have no gaps (ROWS window). Ingestion re-pulls a
-- 48h window every run so gaps heal on their own.
-- ---------------------------------------------------------------------
DROP VIEW IF EXISTS v_model_leaderboard;
DROP VIEW IF EXISTS v_latest_naqi;
DROP VIEW IF EXISTS v_naqi_hourly;

CREATE VIEW v_naqi_hourly AS
WITH roll AS (
    SELECT
        city_id,
        ts_utc,
        is_forecast,
        AVG(pm2_5) OVER w24 AS pm2_5_avg, COUNT(pm2_5) OVER w24 AS pm2_5_n,
        AVG(pm10)  OVER w24 AS pm10_avg,  COUNT(pm10)  OVER w24 AS pm10_n,
        AVG(no2)   OVER w24 AS no2_avg,   COUNT(no2)   OVER w24 AS no2_n,
        AVG(so2)   OVER w24 AS so2_avg,   COUNT(so2)   OVER w24 AS so2_n,
        AVG(o3)    OVER w8  AS o3_avg,    COUNT(o3)    OVER w8  AS o3_n,
        AVG(co)    OVER w8 / 1000.0 AS co_avg,  -- ug/m3 -> mg/m3
        COUNT(co)  OVER w8  AS co_n
    FROM fact_air_quality_hourly
    WINDOW
        w24 AS (PARTITION BY city_id ORDER BY ts_utc ROWS BETWEEN 23 PRECEDING AND CURRENT ROW),
        w8  AS (PARTITION BY city_id ORDER BY ts_utc ROWS BETWEEN 7 PRECEDING AND CURRENT ROW)
),
long AS (
    SELECT city_id, ts_utc, is_forecast, 'pm2_5' AS pollutant, pm2_5_avg AS conc FROM roll WHERE pm2_5_n >= 16
    UNION ALL
    SELECT city_id, ts_utc, is_forecast, 'pm10',  pm10_avg  FROM roll WHERE pm10_n >= 16
    UNION ALL
    SELECT city_id, ts_utc, is_forecast, 'no2',   no2_avg   FROM roll WHERE no2_n  >= 16
    UNION ALL
    SELECT city_id, ts_utc, is_forecast, 'so2',   so2_avg   FROM roll WHERE so2_n  >= 16
    UNION ALL
    SELECT city_id, ts_utc, is_forecast, 'o3',    o3_avg    FROM roll WHERE o3_n   >= 6
    UNION ALL
    SELECT city_id, ts_utc, is_forecast, 'co',    co_avg    FROM roll WHERE co_n   >= 6
),
sub AS (
    SELECT
        l.city_id,
        l.ts_utc,
        l.is_forecast,
        l.pollutant,
        l.conc,
        b.i_lo + (b.i_hi - b.i_lo)
               * ((CASE WHEN l.conc > b.c_hi THEN b.c_hi ELSE l.conc END) - b.c_lo)
               / (b.c_hi - b.c_lo) AS sub_index
    FROM long l
    JOIN ref_naqi_breakpoint b
      ON b.pollutant = l.pollutant
     AND l.conc >= b.c_lo
     AND (l.conc < b.c_hi OR b.is_top = 1)
),
ranked AS (
    SELECT
        sub.*,
        ROW_NUMBER() OVER (PARTITION BY city_id, ts_utc ORDER BY sub_index DESC) AS rn,
        COUNT(*)     OVER (PARTITION BY city_id, ts_utc) AS n_pollutants,
        SUM(CASE WHEN pollutant IN ('pm2_5', 'pm10') THEN 1 ELSE 0 END)
                     OVER (PARTITION BY city_id, ts_utc) AS n_pm
    FROM sub
)
SELECT
    city_id,
    ts_utc,
    is_forecast,
    sub_index    AS naqi,
    CASE
        WHEN sub_index <= 50  THEN 'Good'
        WHEN sub_index <= 100 THEN 'Satisfactory'
        WHEN sub_index <= 200 THEN 'Moderate'
        WHEN sub_index <= 300 THEN 'Poor'
        WHEN sub_index <= 400 THEN 'Very Poor'
        ELSE 'Severe'
    END          AS naqi_band,
    pollutant    AS dominant_pollutant,
    n_pollutants
FROM ranked
WHERE rn = 1
  AND n_pollutants >= 3
  AND n_pm >= 1;

-- ---------------------------------------------------------------------
-- v_latest_naqi : latest observed (not forecast) NAQI per city
-- ---------------------------------------------------------------------
CREATE VIEW v_latest_naqi AS
WITH obs AS (
    SELECT n.*,
           ROW_NUMBER() OVER (PARTITION BY n.city_id ORDER BY n.ts_utc DESC) AS rn
    FROM v_naqi_hourly n
    WHERE n.is_forecast = 0
)
SELECT c.city_name, c.state, o.city_id, o.ts_utc, o.naqi, o.naqi_band, o.dominant_pollutant
FROM obs o
JOIN dim_city c ON c.city_id = o.city_id
WHERE o.rn = 1;

-- ---------------------------------------------------------------------
-- v_model_leaderboard : live accuracy of every model and baseline,
-- scored only against hours that have already passed.
-- ---------------------------------------------------------------------
CREATE VIEW v_model_leaderboard AS
SELECT
    model_name,
    horizon_h,
    COUNT(*)                         AS n_scored,
    AVG(abs_error)                   AS live_mae,
    AVG(CAST(band_hit AS DOUBLE PRECISION)) AS live_band_hit,
    MIN(target_time)                 AS first_target,
    MAX(target_time)                 AS last_target
FROM prediction
WHERE scored_at IS NOT NULL
GROUP BY model_name, horizon_h;
