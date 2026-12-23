"""All settings in one place."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Postgres in production (e.g. a free Neon database), SQLite for local demo/tests.
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'aqi.db'}")
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))

# Any OpenAI-compatible chat API works: Groq, OpenRouter, Mistral, Gemini (OpenAI mode)...
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

# city_id, name, state, lat, lon
CITIES = [
    (1, "Delhi", "Delhi", 28.6139, 77.2090),
    (2, "Mumbai", "Maharashtra", 19.0760, 72.8777),
    (3, "Kolkata", "West Bengal", 22.5726, 88.3639),
    (4, "Chennai", "Tamil Nadu", 13.0827, 80.2707),
    (5, "Bengaluru", "Karnataka", 12.9716, 77.5946),
    (6, "Hyderabad", "Telangana", 17.3850, 78.4867),
    (7, "Pune", "Maharashtra", 18.5204, 73.8567),
    (8, "Ahmedabad", "Gujarat", 23.0225, 72.5714),
    (9, "Lucknow", "Uttar Pradesh", 26.8467, 80.9462),
    (10, "Patna", "Bihar", 25.5941, 85.1376),
]

HORIZONS = [6, 24]          # hours ahead
INGEST_PAST_DAYS = 2        # re-pull a rolling 48h window every run (self-healing)
INGEST_FORECAST_DAYS = 2    # keep CAMS's own forecast too (it is a baseline)
SETTLE_HOURS = 24           # score a forecast only after its actual has stopped changing

# Open-Meteo field -> our column
AIR_FIELDS = {
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "sulphur_dioxide": "so2",
    "ozone": "o3",
    "carbon_monoxide": "co",
    "us_aqi": "us_aqi",
}
WEATHER_FIELDS = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "humidity_pct",
    "wind_speed_10m": "wind_speed_kmh",
    "wind_direction_10m": "wind_dir_deg",
    "precipitation": "precipitation_mm",
    "surface_pressure": "pressure_hpa",
    "boundary_layer_height": "boundary_layer_m",
}

# CPCB NAQI breakpoints: (band, c_lo, c_hi, i_lo, i_hi)
# Units: ug/m3, except CO in mg/m3. Averaging: 24h (PM, NO2, SO2), 8h (O3, CO).
# ASSUMPTION: CPCB's top band ("Severe") is open-ended (e.g. PM2.5 250+).
# To interpolate inside it we use an assumed upper concentration (TOP_C_HI)
# and cap the index at 500.
BANDS = [
    ("Good", 0, 50),
    ("Satisfactory", 50, 100),
    ("Moderate", 100, 200),
    ("Poor", 200, 300),
    ("Very Poor", 300, 400),
    ("Severe", 400, 500),
]
_CUTS = {
    #          Good  Sat   Mod   Poor  VPoor  Severe-start  (assumed top)
    "pm2_5": [0, 30, 60, 90, 120, 250, 380],
    "pm10": [0, 50, 100, 250, 350, 430, 510],
    "no2": [0, 40, 80, 180, 280, 400, 520],
    "so2": [0, 40, 80, 380, 800, 1600, 2100],
    "o3": [0, 50, 100, 168, 208, 748, 1000],
    "co": [0, 1.0, 2.0, 10, 17, 34, 50],
}
NAQI_BREAKPOINTS = [
    (pol, band, cuts[i], cuts[i + 1], i_lo, i_hi, 1 if band == "Severe" else 0)
    for pol, cuts in _CUTS.items()
    for i, (band, i_lo, i_hi) in enumerate(BANDS)
]


def naqi_band(value: float | None) -> str | None:
    """NAQI number -> CPCB band name."""
    if value is None:
        return None
    for band, _lo, hi in BANDS:
        if value <= hi:
            return band
    return "Severe"
