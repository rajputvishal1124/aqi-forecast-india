"""Streamlit dashboard.

    streamlit run dashboard/app.py
    (set DATABASE_URL in .env or Streamlit secrets; defaults to data/aqi.db)
"""
from __future__ import annotations

import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:  # Streamlit Community Cloud keeps settings in st.secrets
    for k in ("DATABASE_URL", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if k in st.secrets and k not in os.environ:
            os.environ[k] = st.secrets[k]
except Exception:
    pass

from aqi import agent, config, db, llm  # noqa: E402

st.set_page_config(page_title="India AQI Forecast", layout="wide")
IST = pd.Timedelta(hours=5, minutes=30)
BAND_COLOR = {"Good": "#00B050", "Satisfactory": "#92D050", "Moderate": "#FFD700",
              "Poor": "#FF9900", "Very Poor": "#FF0000", "Severe": "#C00000"}
BASELINES = {"persistence", "same_hour_yesterday", "cams_api"}


@st.cache_data(ttl=300)
def q(sql: str, params: dict | None = None, ts: tuple = ()) -> pd.DataFrame:
    return db.read_sql(sql, params, parse_ts=ts)


def band_style(v):
    c = BAND_COLOR.get(v)
    return f"background-color: {c}; color: {'white' if v in ('Very Poor', 'Severe') else 'black'}" if c else ""


# ---------------------------------------------------------------- header
st.title("Live AQI forecasts for Indian cities")
st.caption("NAQI = India's National AQI (CPCB), computed in SQL from Open-Meteo / CAMS model data. "
           "Times in IST. Forecasts 6h and 24h ahead, scored against what actually happened.")

latest = q("SELECT * FROM v_latest_naqi ORDER BY naqi DESC", ts=("ts_utc",))
if latest.empty:
    st.warning("No data yet. Run `python -m aqi.db init` and `python -m aqi.ingest`, or `python scripts/demo.py`.")
    st.stop()

cities = latest["city_name"].tolist()
with st.sidebar:
    city = st.selectbox("City", cities)
    horizon = st.radio("Forecast horizon", config.HORIZONS, format_func=lambda h: f"{h} hours ahead", horizontal=True)
    days = st.slider("Days to show", 2, 14, 5)
city_id = int(latest.loc[latest["city_name"] == city, "city_id"].iloc[0])

tab_now, tab_fc, tab_acc, tab_adv, tab_agent, tab_ops = st.tabs(
    ["Now", "Forecast vs actual", "Model accuracy", "Health advisory", "Ask the data (AI agent)", "Pipeline health"])

# ---------------------------------------------------------------- now
with tab_now:
    row = latest[latest["city_id"] == city_id].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{city} NAQI now", f"{row.naqi:.0f}", row.naqi_band, delta_color="off")
    c2.metric("Main pollutant", str(row.dominant_pollutant).upper().replace("_", "."))
    c3.metric("Observed at (IST)", (row.ts_utc + IST).strftime("%d %b, %I %p"))
    show = latest[["city_name", "state", "naqi", "naqi_band", "dominant_pollutant"]].copy()
    show["naqi"] = show["naqi"].round(0)
    show.columns = ["City", "State", "NAQI", "Band", "Main pollutant"]
    st.dataframe(show.style.map(band_style, subset=["Band"]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- forecast vs actual
with tab_fc:
    end = latest["ts_utc"].max()
    start = db.fmt_ts(end - timedelta(days=days))
    actual = q("SELECT ts_utc, naqi FROM v_naqi_hourly WHERE city_id = :c AND is_forecast = 0 AND ts_utc >= :s",
               {"c": city_id, "s": start}, ts=("ts_utc",))
    preds = q("SELECT target_time, model_name, predicted_naqi FROM prediction "
              "WHERE city_id = :c AND horizon_h = :h AND target_time >= :s",
              {"c": city_id, "h": horizon, "s": start}, ts=("target_time",))
    chart = actual.rename(columns={"ts_utc": "time", "naqi": "actual"}).set_index("time")
    if not preds.empty:
        p = preds.pivot_table(index="target_time", columns="model_name", values="predicted_naqi")
        chart = chart.join(p, how="outer")
    chart.index = chart.index + IST
    st.line_chart(chart, y_label="NAQI", x_label="Time (IST)")
    st.caption(f"Each line is a {horizon}h-ahead forecast plotted at the hour it was forecasting. "
               "Forecasts to the right of 'actual' are still in the future.")

# ---------------------------------------------------------------- accuracy
with tab_acc:
    lb = q("SELECT * FROM v_model_leaderboard WHERE horizon_h = :h ORDER BY live_mae", {"h": horizon})
    st.subheader(f"Live accuracy, {horizon}h ahead")
    st.caption("MAE = on average, how many NAQI points the forecast missed by (lower is better). "
               "Band hit = how often it got the AQI category right.")
    if lb.empty:
        st.info("Nothing scored yet - forecasts are scored 24h after their target hour.")
    else:
        lb["type"] = lb["model_name"].map(lambda m: "baseline" if m in BASELINES else "model")
        lb = lb[["model_name", "type", "n_scored", "live_mae", "live_band_hit"]]
        lb.columns = ["Model / baseline", "Type", "Forecasts scored", "Live MAE", "Band hit rate"]
        st.dataframe(lb.style.format({"Live MAE": "{:.1f}", "Band hit rate": "{:.0%}"}), hide_index=True, width="stretch")
    reg = q("SELECT model_name, trained_at, train_rows, cv_mae, cv_band_hit, baseline_mae, is_champion "
            "FROM model_registry WHERE horizon_h = :h AND trained_at = (SELECT MAX(trained_at) FROM model_registry WHERE horizon_h = :h)",
            {"h": horizon})
    st.subheader("Cross-validation at last training (TimeSeriesSplit, 5 folds)")
    st.dataframe(reg, hide_index=True, width="stretch")

# ---------------------------------------------------------------- advisory
with tab_adv:
    adv = q("SELECT * FROM ai_advisory WHERE city_id = :c ORDER BY issued_at DESC LIMIT 1", {"c": city_id})
    if adv.empty:
        st.info("No advisory yet. Run `python -m aqi.advisory`.")
    else:
        a = adv.iloc[0]
        st.markdown(f"### {city}")
        st.write(a.advisory_text)
        source = "template (LLM output failed the number check or no LLM set)" if a.used_fallback else f"LLM ({a.llm_model})"
        st.caption(f"Written by: {source} · number check passed: {'yes' if a.passed_check else 'no'} · prompt {a.prompt_version}")
        with st.expander("The only facts the LLM was allowed to use"):
            st.json(json.loads(a.facts_json))
        with st.expander("Check details"):
            st.json(json.loads(a.check_details or "{}"))

# ---------------------------------------------------------------- agent
with tab_agent:
    st.write("Ask a question in plain English. The agent decides which tools to use "
             "(read-only SQL, leaderboard, pipeline health), runs them, and answers with real numbers.")
    question = st.text_input("Question", "Which 3 cities had the worst average NAQI in the last 3 days, and how accurate were our 24h forecasts there?")
    if not llm.is_configured():
        st.warning("Set LLM_API_KEY (Groq / OpenRouter / any OpenAI-compatible API) to use the agent.")
    elif st.button("Ask"):
        with st.spinner("Agent is working..."):
            out = agent.run("ask", question)
        st.markdown(out["answer"])
        with st.expander(f"What the agent did ({out['steps']} tool calls)"):
            for t in out["trace"]:
                st.markdown(f"**{t['tool']}** `{json.dumps(t['args'])[:400]}`")
                st.code(t["result_preview"], language="json")

# ---------------------------------------------------------------- ops
with tab_ops:
    st.json(agent.check_pipeline_health())
    runs = q("SELECT job_name, status, started_at, finished_at, rows_written FROM pipeline_run ORDER BY started_at DESC LIMIT 30")
    st.dataframe(runs, hide_index=True, width="stretch")
