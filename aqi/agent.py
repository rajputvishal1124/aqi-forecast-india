"""Agentic AI part: an LLM that decides which tools to call, in what order,
to answer a question or to look after the pipeline.

Two modes:
  ask      -> "Which city was worst this week and how good were our 24h
              forecasts there?" The agent looks at the schema, writes SQL,
              checks results and answers with real numbers.
  watchdog -> runs daily in GitHub Actions. Checks data freshness, failed
              jobs and live model accuracy; if the champion model is losing
              to a simple baseline it can REQUEST a retrain.

Guardrails (the part interviewers care about):
  * SQL tool is read-only: SELECT/WITH only, one statement, row limit.
  * request_retrain is checked by code: the request is accepted only if the
    numbers really show a problem. The agent proposes, code decides.
  * Max 8 steps per task, and every tool call is logged in pipeline_run.

Usage:
    python -m aqi.agent ask "Which city had the worst air yesterday?"
    python -m aqi.agent watchdog
"""
from __future__ import annotations

import json
import re
import sys
from datetime import timedelta

import pandas as pd

from . import config, db, llm

MAX_STEPS = 8
ROW_LIMIT = 200

SCHEMA_DOC = """
Tables and views (timestamps are UTC; IST = UTC + 5:30):
- dim_city(city_id, city_name, state, latitude, longitude)
- fact_air_quality_hourly(city_id, ts_utc, pm2_5, pm10, no2, so2, o3, co [ug/m3], us_aqi, is_forecast)
- fact_weather_hourly(city_id, ts_utc, temperature_c, humidity_pct, wind_speed_kmh, wind_dir_deg, precipitation_mm, pressure_hpa, boundary_layer_m, is_forecast)
- v_naqi_hourly(city_id, ts_utc, is_forecast, naqi, naqi_band, dominant_pollutant)  <- Indian AQI; use is_forecast = 0 for real observed hours
- v_latest_naqi(city_name, state, city_id, ts_utc, naqi, naqi_band, dominant_pollutant)
- prediction(city_id, issued_at, target_time, horizon_h, model_name, predicted_naqi, actual_naqi, abs_error, band_hit, scored_at)
- v_model_leaderboard(model_name, horizon_h, n_scored, live_mae, live_band_hit)
- model_registry(model_version, model_name, horizon_h, trained_at, cv_mae, baseline_mae, is_champion)
- pipeline_run(run_id, job_name, status, started_at, finished_at, rows_written, details)
- ai_advisory(advisory_id, city_id, issued_at, advisory_text, passed_check, used_fallback)
"""

SYSTEM_ASK = f"""You are a data analyst agent for an Indian air quality (NAQI) forecasting pipeline.
Answer the user's question using the tools. Always get numbers from tools; never guess numbers.
Write SQL that works on both PostgreSQL and SQLite (no LIMIT inside subqueries of views, no date functions beyond comparisons on 'YYYY-MM-DD HH:MM:SS' strings).
When done, answer in at most 6 short lines of simple English, and say which table or view the numbers came from.
{SCHEMA_DOC}"""

SYSTEM_WATCHDOG = f"""You are the on-call agent for an air quality forecasting pipeline.
Your job: 1) call check_pipeline_health, 2) call get_leaderboard for 6 and 24 hours,
3) decide if anything needs action. If the champion model has a worse live MAE than a baseline
for the same horizon, or training is stale, call request_retrain with a short reason.
Finish with a short status report (max 6 lines): what is healthy, what is not, what you did.
{SCHEMA_DOC}"""


# ------------------------------------------------------------------ tools
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|pragma|copy|grant|revoke|vacuum)\b",
    re.IGNORECASE,
)


def run_sql(query: str) -> dict:
    q = query.strip().rstrip(";").strip()
    if ";" in q:
        return {"error": "Only one statement allowed."}
    if not re.match(r"^(select|with)\b", q, re.IGNORECASE):
        return {"error": "Only SELECT / WITH queries are allowed."}
    if _FORBIDDEN.search(q):
        return {"error": "Query contains a forbidden keyword; this tool is read-only."}
    try:
        df = db.read_sql(f"SELECT * FROM ({q}) AS agent_q LIMIT {ROW_LIMIT}")
    except Exception as exc:
        return {"error": str(exc).splitlines()[0][:300]}
    return {"rows": json.loads(df.round(2).to_json(orient="records", date_format="iso")), "row_count": len(df)}


def get_leaderboard(horizon_h: int) -> dict:
    df = db.read_sql(
        "SELECT model_name, n_scored, live_mae, live_band_hit FROM v_model_leaderboard "
        "WHERE horizon_h = :h ORDER BY live_mae",
        {"h": int(horizon_h)},
    )
    champ = db.read_sql(
        "SELECT model_name, cv_mae, baseline_mae, trained_at FROM model_registry WHERE horizon_h = :h AND is_champion = 1",
        {"h": int(horizon_h)},
    )
    return {
        "live": json.loads(df.round(2).to_json(orient="records")),
        "champion": json.loads(champ.round(2).to_json(orient="records", date_format="iso")),
    }


def check_pipeline_health() -> dict:
    latest = db.read_sql(
        "SELECT city_id, MAX(ts_utc) AS last_obs FROM v_naqi_hourly WHERE is_forecast = 0 GROUP BY city_id",
        parse_ts=["last_obs"],
    )
    newest = latest["last_obs"].max() if not latest.empty else None
    stale = latest[latest["last_obs"] < newest - timedelta(hours=3)] if newest is not None else latest
    lag_h = None if newest is None else round((pd.Timestamp(db.utc_now()) - newest).total_seconds() / 3600, 1)
    runs = db.read_sql(
        """SELECT job_name, status, started_at FROM pipeline_run p
           WHERE started_at = (SELECT MAX(started_at) FROM pipeline_run q WHERE q.job_name = p.job_name)"""
    )
    since = db.fmt_ts(db.utc_now() - timedelta(hours=24))
    fails = db.read_sql(
        "SELECT job_name, COUNT(*) AS n FROM pipeline_run WHERE status = 'failed' AND started_at >= :s GROUP BY job_name",
        {"s": since},
    )
    return {
        "newest_observed_hour_utc": None if newest is None else str(newest),
        "hours_since_newest_data": lag_h,
        "cities_behind_by_3h_plus": stale["city_id"].tolist(),
        "last_run_per_job": json.loads(runs.to_json(orient="records", date_format="iso")),
        "failures_last_24h": json.loads(fails.to_json(orient="records")),
    }


def _retrain_evidence() -> dict:
    """Code-side check behind request_retrain."""
    lb = db.read_sql("SELECT * FROM v_model_leaderboard")
    champs = db.read_sql("SELECT model_name, horizon_h, trained_at FROM model_registry WHERE is_champion = 1",
                         parse_ts=["trained_at"])
    problems = []
    for c in champs.itertuples():
        h = lb[lb["horizon_h"] == c.horizon_h]
        champ = h[h["model_name"] == c.model_name]
        base = h[h["model_name"].isin(["persistence", "same_hour_yesterday", "cams_api"])]
        if not champ.empty and not base.empty and champ["n_scored"].iloc[0] >= 30:
            if champ["live_mae"].iloc[0] > base["live_mae"].min():
                problems.append(f"{c.horizon_h}h champion {c.model_name} live MAE {champ['live_mae'].iloc[0]:.1f} "
                                f"> best baseline {base['live_mae'].min():.1f}")
        if pd.Timestamp(db.utc_now()) - c.trained_at > pd.Timedelta(days=7):
            problems.append(f"{c.horizon_h}h champion trained more than 7 days ago")
    if champs.empty:
        problems.append("no champion model registered")
    return {"problems": problems}


def request_retrain(reason: str) -> dict:
    ev = _retrain_evidence()
    if not ev["problems"]:
        return {"accepted": False, "why": "Numbers do not show a problem; retrain not requested.", **ev}
    with db.track_run("agent_watchdog") as r:
        r.status = "retrain_requested"
        r.details = {"agent_reason": reason, **ev}
    return {"accepted": True, **ev}


TOOL_FUNCS = {
    "run_sql": run_sql,
    "get_leaderboard": get_leaderboard,
    "check_pipeline_health": check_pipeline_health,
    "request_retrain": request_retrain,
}

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Run ONE read-only SELECT query on the AQI database. Returns at most 200 rows.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_leaderboard",
        "description": "Live forecast accuracy (MAE, band hit rate) of every model and baseline for one horizon, plus the champion's cross-validation scores.",
        "parameters": {"type": "object", "properties": {"horizon_h": {"type": "integer", "enum": [6, 24]}}, "required": ["horizon_h"]}}},
    {"type": "function", "function": {
        "name": "check_pipeline_health",
        "description": "Data freshness per city, latest status of each job, failures in the last 24h.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "request_retrain",
        "description": "Ask for the models to be retrained. Code double-checks the evidence before accepting.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]


# ------------------------------------------------------------------ loop
def run_agent(task: str, mode: str = "ask", chat_fn: llm.ChatFn | None = None) -> dict:
    chat_fn = chat_fn or llm.chat
    allowed = set(TOOL_FUNCS) if mode == "watchdog" else {"run_sql", "get_leaderboard", "check_pipeline_health"}
    specs = [t for t in TOOL_SPECS if t["function"]["name"] in allowed]
    messages = [{"role": "system", "content": SYSTEM_WATCHDOG if mode == "watchdog" else SYSTEM_ASK},
                {"role": "user", "content": task}]
    trace, answer = [], None
    for _step in range(MAX_STEPS):
        msg = chat_fn(messages, specs)
        calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": calls} if calls else {})})
        if not calls:
            answer = msg.get("content")
            break
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if name not in allowed:
                result = {"error": f"tool {name} is not allowed in {mode} mode"}
            else:
                try:
                    result = TOOL_FUNCS[name](**args)
                except Exception as exc:
                    result = {"error": str(exc)[:300]}
            trace.append({"tool": name, "args": args, "result_preview": json.dumps(result, default=str)[:500]})
            messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": json.dumps(result, default=str)[:8000]})
    if answer is None:
        answer = "Stopped after the step limit without a final answer."
    return {"answer": answer, "trace": trace, "steps": len(trace)}


def watchdog_without_llm() -> dict:
    """Same checks as the watchdog agent, as fixed rules (used when no API key)."""
    health = check_pipeline_health()
    ev = _retrain_evidence()
    action = request_retrain("rule-based watchdog") if ev["problems"] else {"accepted": False}
    return {"answer": json.dumps({"health": health, "problems": ev["problems"], "retrain": action}, default=str, indent=2),
            "trace": [], "steps": 0}


def run(mode: str, task: str | None = None, chat_fn: llm.ChatFn | None = None) -> dict:
    with db.track_run(f"agent_{mode}") as r:
        if mode == "watchdog" and chat_fn is None and not llm.is_configured():
            out = watchdog_without_llm()
        else:
            out = run_agent(task or "Run your daily check.", mode, chat_fn)
        r.rows_written = out["steps"]
        r.details = {"task": task, "answer": out["answer"], "trace": out["trace"]}
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("ask", "watchdog"):
        print('usage: python -m aqi.agent ask "question" | python -m aqi.agent watchdog')
        sys.exit(1)
    result = run(sys.argv[1], " ".join(sys.argv[2:]) or None)
    for t in result["trace"]:
        print(f"-> {t['tool']}({t['args']})")
    print("\n" + str(result["answer"]))
