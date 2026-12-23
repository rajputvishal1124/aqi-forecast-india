import json

from aqi import agent
from aqi.advisory import check_text, template_advisory, write_advisory

FACTS = {
    "city": "Delhi", "observed_at_ist": "17 Dec, 02 PM IST", "naqi_now": 312, "band_now": "Very Poor",
    "main_pollutant": "PM2.5", "forecast_hours": [6, 24], "naqi_in_6h": 298, "band_in_6h": "Poor",
    "naqi_in_24h": 335, "band_in_24h": "Very Poor",
}


# ---------------------------------------------------------------- GenAI guard
def test_check_accepts_text_using_only_facts():
    ok, _ = check_text("Delhi's PM2.5-driven NAQI is 312 (Very Poor) and may reach 335 in 24 hours.", FACTS)
    assert ok


def test_check_rejects_invented_number():
    ok, d = check_text("NAQI is 312 now; expect a 40% rise to 335.", FACTS)
    assert not ok and d["bad_numbers"] == ["40"]


def test_check_rejects_wrong_band():
    ok, d = check_text("Air is Severe right now at 312.", FACTS)
    assert not ok and d["bad_bands"] == ["Severe"]


def test_bad_llm_output_falls_back_to_template():
    def lying_llm(_m, _t=None):
        return {"content": "NAQI 312 now, will hit 450 tonight. Stay inside for 3 days."}
    out = write_advisory(FACTS, lying_llm)
    assert out["used_fallback"] and out["passed"]
    assert out["text"] == template_advisory(FACTS)


def test_good_llm_output_is_kept():
    text = "Delhi's air is Very Poor (NAQI 312), mainly PM2.5, and stays Very Poor (335) over the next 24 hours. Keep children indoors; wear a mask outside."
    out = write_advisory(FACTS, lambda _m, _t=None: {"content": text})
    assert not out["used_fallback"] and out["text"] == text


# ---------------------------------------------------------------- agent guardrails
def test_sql_tool_is_read_only(seeded_db):
    assert "error" in agent.run_sql("DELETE FROM dim_city")
    assert "error" in agent.run_sql("SELECT 1; DROP TABLE dim_city")
    assert "error" in agent.run_sql("WITH x AS (SELECT 1) UPDATE dim_city SET state = 'x'")
    ok = agent.run_sql("SELECT city_name FROM dim_city ORDER BY city_id")
    assert ok["row_count"] == 10


def test_agent_loop_uses_tools_then_answers(seeded_db):
    """A scripted fake LLM: call run_sql, then answer from the result."""
    calls = iter([
        {"content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
            "name": "run_sql",
            "arguments": json.dumps({"query": "SELECT c.city_name, AVG(n.naqi) AS avg_naqi FROM v_naqi_hourly n "
                                               "JOIN dim_city c ON c.city_id = n.city_id GROUP BY c.city_name ORDER BY avg_naqi DESC"})}}]},
        {"content": "Delhi had the worst average NAQI (source: v_naqi_hourly)."},
    ])
    out = agent.run_agent("Which city is worst?", "ask", lambda _m, _t=None: next(calls))
    assert out["steps"] == 1 and out["trace"][0]["tool"] == "run_sql"
    assert "Delhi" in out["trace"][0]["result_preview"]
    assert out["answer"].startswith("Delhi")


def test_ask_mode_cannot_request_retrain(seeded_db):
    calls = iter([
        {"content": "", "tool_calls": [{"id": "1", "function": {"name": "request_retrain", "arguments": '{"reason": "x"}'}}]},
        {"content": "done"},
    ])
    out = agent.run_agent("retrain please", "ask", lambda _m, _t=None: next(calls))
    assert "not allowed" in out["trace"][0]["result_preview"]


def test_retrain_request_needs_evidence(seeded_db, monkeypatch):
    monkeypatch.setattr(agent, "_retrain_evidence", lambda: {"problems": []})
    assert agent.request_retrain("feels off")["accepted"] is False
