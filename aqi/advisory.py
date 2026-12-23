"""GenAI part: an LLM writes a short health advisory per city, built ONLY from
verified numbers.

Flow per city:
  1. facts   -> pull numbers from the database (current NAQI, band, forecasts)
                + CPCB's own health note for each band. This JSON is the
                only thing the LLM sees.
  2. write   -> LLM turns the facts into plain-English advice.
  3. check   -> every number in the text must appear in the facts, and every
                AQI band word must be one of the facts' bands.
  4. fallback-> if the check fails (or no API key / API error), use a plain
                template built from the same facts. Nothing unchecked is shown.
  5. log     -> facts, text, model, prompt version and check result go to ai_advisory.
"""
from __future__ import annotations

import json
import re
import uuid

import pandas as pd

from . import config, db, llm

PROMPT_VERSION = "advisory-v1"

# Health impact per band, paraphrased from CPCB's NAQI health statements.
CPCB_HEALTH = {
    "Good": "Minimal impact.",
    "Satisfactory": "Minor breathing discomfort for sensitive people.",
    "Moderate": "Breathing discomfort for people with lung or heart disease, children and older adults.",
    "Poor": "Breathing discomfort for most people on long exposure.",
    "Very Poor": "Respiratory illness for people on long exposure.",
    "Severe": "Affects healthy people; serious impact on people with existing diseases.",
}

SYSTEM_PROMPT = """You write short public health advisories about air quality in Indian cities.
Rules:
- Use ONLY the numbers that appear in FACTS. Do not write any other number: no percentages, times, distances, dates or counts.
- Use only these AQI band names exactly as given in FACTS.
- Plain, simple English. At most 80 words. No headings, no markdown.
- Structure: one sentence on air quality now, one sentence on the next 24 hours, then two short practical tips (one for sensitive groups such as children, older adults and people with asthma)."""

BAND_WORDS = ["Very Poor", "Satisfactory", "Moderate", "Severe", "Poor"]  # "Very Poor" before "Poor"
POLLUTANT_TOKENS = re.compile(r"PM\s?2\.5|PM\s?10|NO2|SO2|O3|\bCO\b", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:\.\d+)?")
POLLUTANT_LABEL = {"pm2_5": "PM2.5", "pm10": "PM10", "no2": "NO2", "so2": "SO2", "o3": "O3", "co": "CO"}


# ------------------------------------------------------------------ facts
def build_facts() -> list[dict]:
    now = db.read_sql("SELECT * FROM v_latest_naqi", parse_ts=["ts_utc"])
    preds = db.read_sql(
        """
        WITH champ AS (SELECT DISTINCT model_name FROM model_registry WHERE is_champion = 1),
        latest AS (SELECT city_id, MAX(issued_at) AS issued_at FROM prediction GROUP BY city_id)
        SELECT p.city_id, p.horizon_h, p.model_name, p.predicted_naqi, p.predicted_band
        FROM prediction p
        JOIN latest l ON l.city_id = p.city_id AND l.issued_at = p.issued_at
        WHERE p.model_name IN (SELECT model_name FROM champ) OR p.model_name = 'persistence'
        """
    )
    facts = []
    for r in now.itertuples():
        f = {
            "city": r.city_name,
            "observed_at_ist": (pd.Timestamp(r.ts_utc) + pd.Timedelta(hours=5, minutes=30)).strftime("%d %b, %I %p IST"),
            "naqi_now": int(round(r.naqi)),
            "band_now": r.naqi_band,
            "main_pollutant": POLLUTANT_LABEL.get(r.dominant_pollutant, r.dominant_pollutant),
            "forecast_hours": [6, 24],
        }
        mine = preds[preds["city_id"] == r.city_id]
        for h in config.HORIZONS:
            ph = mine[mine["horizon_h"] == h]
            if ph.empty:
                continue
            # prefer the champion model, fall back to persistence
            pick = ph[ph["model_name"] != "persistence"]
            row = (pick if not pick.empty else ph).iloc[0]
            f[f"naqi_in_{h}h"] = int(round(row["predicted_naqi"]))
            f[f"band_in_{h}h"] = row["predicted_band"]
        f["health_note"] = {b: CPCB_HEALTH[b] for b in {f["band_now"], f.get("band_in_24h", f["band_now"])}}
        facts.append({"city_id": int(r.city_id), "facts": f})
    return facts


# ------------------------------------------------------------------ check
def _allowed_numbers(facts: dict) -> set[str]:
    nums = set()
    for m in NUMBER.findall(json.dumps(facts)):
        nums.update({m, str(int(float(m)))})  # "02" -> "2", "6.0" -> "6"
        if "." in m:
            nums.add(m.rstrip("0").rstrip("."))
    return nums


def check_text(text: str, facts: dict) -> tuple[bool, dict]:
    """True only if every number and band word in the text comes from facts."""
    allowed = _allowed_numbers(facts)
    cleaned = POLLUTANT_TOKENS.sub(" ", text)
    bad_numbers = [n for n in NUMBER.findall(cleaned) if n not in allowed]

    allowed_bands = {v for k, v in facts.items() if k.startswith("band")}
    found_bands, rest = [], text
    for w in BAND_WORDS:
        if w in rest:
            found_bands.append(w)
            rest = rest.replace(w, " ")
    bad_bands = [b for b in found_bands if b not in allowed_bands]
    too_long = len(text.split()) > 110
    ok = not bad_numbers and not bad_bands and not too_long and bool(text.strip())
    return ok, {"bad_numbers": bad_numbers, "bad_bands": bad_bands, "too_long": too_long}


# ------------------------------------------------------------------ write
def template_advisory(f: dict) -> str:
    parts = [f"{f['city']}: air quality is {f['band_now']} (NAQI {f['naqi_now']}), mainly {f['main_pollutant']}."]
    if "naqi_in_24h" in f:
        parts.append(f"Expected in 24 hours: {f['band_in_24h']} (NAQI {f['naqi_in_24h']}).")
    order = list(CPCB_HEALTH)  # Good ... Severe
    worst = max([f["band_now"], f.get("band_in_24h", f["band_now"])], key=order.index)
    parts.append(CPCB_HEALTH[worst])
    if worst in ("Poor", "Very Poor", "Severe"):
        parts.append("Limit long outdoor activity; sensitive groups should stay indoors and wear a well-fitted mask outside.")
    elif worst == "Moderate":
        parts.append("Sensitive groups should reduce long or heavy outdoor activity.")
    else:
        parts.append("Outdoor activity is fine for most people.")
    return " ".join(parts)


def write_advisory(facts: dict, chat_fn: llm.ChatFn) -> dict:
    text, model, used_fallback, details = None, None, False, {}
    try:
        msg = chat_fn(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "FACTS:\n" + json.dumps(facts, indent=2)},
            ],
            None,
        )
        text = (msg.get("content") or "").strip()
        model = config.LLM_MODEL
    except Exception as exc:
        details["llm_error"] = str(exc)[:300]

    passed = False
    if text:
        passed, check = check_text(text, facts)
        details.update(check)
    if not passed:
        used_fallback = True
        text = template_advisory(facts)
        passed, check2 = check_text(text, facts)  # the template must pass too
        details["fallback_check"] = check2
    return dict(text=text, model=model if not used_fallback else "template", passed=passed,
                used_fallback=used_fallback, details=details)


def _no_llm(_messages, _tools=None):
    raise RuntimeError("LLM_API_KEY not set")


def run(chat_fn: llm.ChatFn | None = None) -> int:
    if chat_fn is None:
        if llm.is_configured():
            chat_fn = llm.chat
        else:
            print("LLM_API_KEY not set - advisories will use the template (still number-checked).")
            chat_fn = _no_llm

    with db.track_run("advisory") as run_ctx:
        rows = []
        for item in build_facts():
            out = write_advisory(item["facts"], chat_fn)
            rows.append(dict(
                advisory_id=str(uuid.uuid4()), city_id=item["city_id"], issued_at=db.utc_now(),
                facts_json=json.dumps(item["facts"]), advisory_text=out["text"], llm_model=out["model"],
                prompt_version=PROMPT_VERSION, passed_check=int(out["passed"]),
                used_fallback=int(out["used_fallback"]), check_details=json.dumps(out["details"]),
                run_id=run_ctx.run_id,
            ))
        run_ctx.rows_written = db.upsert("ai_advisory", rows, keys=["advisory_id"], update=False)
        run_ctx.details = {"fallbacks": sum(r["used_fallback"] for r in rows)}
    return run_ctx.rows_written


if __name__ == "__main__":
    print(f"advisories written: {run()}")
