"""Auto-generated weekly Excel report (openpyxl).

Sheets:
  Summary            latest NAQI per city, 24h forecast, change (Excel formula), advisory
  Model Accuracy     live leaderboard + "beats best baseline?" (Excel formula)
  Hourly NAQI (7d)   city-by-hour table (IST) + line chart
  Forecast vs Actual every scored 24h forecast of the last 7 days, with error formulas
  Pipeline Runs      last 50 job runs

Usage: python -m aqi.report_excel   -> reports/aqi_report_<date>.xlsx
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from . import config, db

FONT = "Arial"
BAND_FILL = {  # CPCB colour scale
    "Good": "00B050", "Satisfactory": "92D050", "Moderate": "FFFF00",
    "Poor": "FF9900", "Very Poor": "FF0000", "Severe": "C00000",
}
HEADER_FILL = PatternFill("solid", fgColor="1F3864")
THIN = Side(style="thin", color="D9D9D9")
IST = pd.Timedelta(hours=5, minutes=30)


def _header(ws, row: int, headers: list[str]) -> None:
    for i, h in enumerate(headers, 1):
        c = ws.cell(row=row, column=i, value=h)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HEADER_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _style_body(ws, first_row: int) -> None:
    for row in ws.iter_rows(min_row=first_row):
        for c in row:
            if c.font is None or not c.font.bold:
                c.font = Font(name=FONT, size=10, color=c.font.color if c.font else None)
            c.border = Border(bottom=THIN)


def _widths(ws, widths: dict[str, float]) -> None:
    for col, w in widths.items():
        ws.column_dimensions[col].width = w


def _title(ws, text: str, sub: str) -> None:
    ws["A1"] = text
    ws["A1"].font = Font(name=FONT, size=14, bold=True)
    ws["A2"] = sub
    ws["A2"].font = Font(name=FONT, size=9, italic=True, color="595959")


def _band_cell(cell, band) -> None:
    if band in BAND_FILL:
        cell.fill = PatternFill("solid", fgColor=BAND_FILL[band])
        if band in ("Very Poor", "Severe"):
            cell.font = Font(name=FONT, size=10, color="FFFFFF", bold=True)


# ------------------------------------------------------------------ data
def _data(now):
    week_ago = db.fmt_ts(now - timedelta(days=7))
    latest = db.read_sql("SELECT * FROM v_latest_naqi ORDER BY naqi DESC", parse_ts=["ts_utc"])
    day_ago = db.read_sql(
        """SELECT n.city_id, n.naqi AS naqi_24h_ago FROM v_naqi_hourly n
           JOIN v_latest_naqi l ON l.city_id = n.city_id
           WHERE n.is_forecast = 0 AND n.ts_utc = :t""",
        {"t": db.fmt_ts(latest["ts_utc"].max() - timedelta(hours=24))} if not latest.empty else {"t": ""},
    )
    fc = db.read_sql(
        """WITH champ AS (SELECT model_name FROM model_registry WHERE is_champion = 1 AND horizon_h = 24),
                last AS (SELECT MAX(issued_at) AS t FROM prediction)
           SELECT p.city_id, p.predicted_naqi AS forecast_24h, p.predicted_band AS forecast_band
           FROM prediction p, last
           WHERE p.issued_at = last.t AND p.horizon_h = 24 AND p.model_name IN (SELECT model_name FROM champ)"""
    )
    adv = db.read_sql(
        """SELECT a.city_id, a.advisory_text FROM ai_advisory a
           WHERE a.issued_at = (SELECT MAX(issued_at) FROM ai_advisory b WHERE b.city_id = a.city_id)"""
    )
    summary = latest.merge(day_ago, on="city_id", how="left").merge(fc, on="city_id", how="left").merge(adv, on="city_id", how="left")
    lb = db.read_sql("SELECT * FROM v_model_leaderboard ORDER BY horizon_h, live_mae")
    hourly = db.read_sql(
        """SELECT c.city_name, n.ts_utc, n.naqi FROM v_naqi_hourly n JOIN dim_city c ON c.city_id = n.city_id
           WHERE n.is_forecast = 0 AND n.ts_utc >= :s""",
        {"s": week_ago}, parse_ts=["ts_utc"],
    )
    fva = db.read_sql(
        """SELECT c.city_name, p.target_time, p.model_name, p.predicted_naqi, p.actual_naqi, p.predicted_band, p.actual_band
           FROM prediction p JOIN dim_city c ON c.city_id = p.city_id
           WHERE p.horizon_h = 24 AND p.scored_at IS NOT NULL AND p.target_time >= :s
           ORDER BY p.target_time DESC, c.city_name, p.model_name""",
        {"s": week_ago}, parse_ts=["target_time"],
    )
    runs = db.read_sql(
        "SELECT job_name, status, started_at, finished_at, rows_written FROM pipeline_run ORDER BY started_at DESC LIMIT 50",
        parse_ts=["started_at", "finished_at"],
    )
    return summary, lb, hourly, fva, runs


# ------------------------------------------------------------------ sheets
def build(path=None):
    now = db.utc_now()
    summary, lb, hourly, fva, runs = _data(now)
    wb = Workbook()
    gen = f"Generated {(pd.Timestamp(now) + IST):%d %b %Y, %I:%M %p} IST. NAQI = CPCB National AQI, computed from Open-Meteo (CAMS model) data."

    # --- Summary
    ws = wb.active
    ws.title = "Summary"
    _title(ws, "Air Quality Report - Indian Cities", gen)
    heads = ["City", "State", "Observed (IST)", "NAQI now", "Band now", "Main pollutant",
             "NAQI 24h ago", "Change vs 24h ago", "Forecast in 24h", "Forecast band", "Health advisory"]
    _header(ws, 4, heads)
    for i, r in enumerate(summary.itertuples(), start=5):
        ws.cell(i, 1, r.city_name)
        ws.cell(i, 2, r.state)
        ws.cell(i, 3, (pd.Timestamp(r.ts_utc) + IST).to_pydatetime()).number_format = "dd-mmm hh:mm"
        ws.cell(i, 4, round(float(r.naqi))).number_format = "0"
        _band_cell(ws.cell(i, 5, r.naqi_band), r.naqi_band)
        ws.cell(i, 6, str(r.dominant_pollutant).upper().replace("_", "."))
        ws.cell(i, 7, None if pd.isna(r.naqi_24h_ago) else round(float(r.naqi_24h_ago))).number_format = "0"
        ws.cell(i, 8, f'=IF(G{i}="","",D{i}-G{i})').number_format = '+0;-0;0'
        ws.cell(i, 9, None if pd.isna(r.forecast_24h) else round(float(r.forecast_24h))).number_format = "0"
        fb = None if pd.isna(r.forecast_band) else r.forecast_band
        _band_cell(ws.cell(i, 10, fb), fb)
        ws.cell(i, 11, r.advisory_text if isinstance(r.advisory_text, str) else "").alignment = Alignment(wrap_text=True, vertical="top")
    last = 4 + len(summary)
    if len(summary):
        ws.conditional_formatting.add(f"H5:H{last}", CellIsRule(operator="greaterThan", formula=["0"], font=Font(name=FONT, color="C00000", bold=True)))
        ws.conditional_formatting.add(f"H5:H{last}", CellIsRule(operator="lessThan", formula=["0"], font=Font(name=FONT, color="00803C", bold=True)))
        ws.cell(last + 2, 1, "Average NAQI now").font = Font(name=FONT, bold=True)
        ws.cell(last + 2, 4, f"=AVERAGE(D5:D{last})").number_format = "0"
        ws.cell(last + 3, 1, "Cities Poor or worse").font = Font(name=FONT, bold=True)
        ws.cell(last + 3, 4, f'=COUNTIF(D5:D{last},">200")')
        ws.cell(last + 4, 1, "Change column is a formula (NAQI now - NAQI 24h ago). Red = worse, green = better.").font = Font(name=FONT, size=9, italic=True)
    _style_body(ws, 5)
    _widths(ws, {"A": 13, "B": 15, "C": 14, "D": 10, "E": 13, "F": 12, "G": 11, "H": 11, "I": 11, "J": 13, "K": 70})
    ws.freeze_panes = "B5"

    # --- Model Accuracy
    ws = wb.create_sheet("Model Accuracy")
    _title(ws, "Live forecast accuracy", "Scored only on hours that have passed (+24h settle). MAE = average miss in NAQI points; lower is better.")
    _header(ws, 4, ["Horizon (h)", "Model / baseline", "Type", "Forecasts scored", "Live MAE", "Band hit rate", "Best baseline MAE", "Beats best baseline?"])
    baselines = {"persistence", "same_hour_yesterday", "cams_api"}
    rows = list(lb.itertuples())
    for i, r in enumerate(rows, start=5):
        ws.cell(i, 1, int(r.horizon_h))
        ws.cell(i, 2, r.model_name)
        ws.cell(i, 3, "baseline" if r.model_name in baselines else "model")
        ws.cell(i, 4, int(r.n_scored)).number_format = "#,##0"
        ws.cell(i, 5, round(float(r.live_mae), 2)).number_format = "0.0"
        ws.cell(i, 6, round(float(r.live_band_hit), 4)).number_format = "0.0%"
    if rows:
        end = 4 + len(rows)
        for i in range(5, end + 1):
            ws.cell(i, 7, f'=_xlfn.MINIFS($E$5:$E${end},$A$5:$A${end},A{i},$C$5:$C${end},"baseline")').number_format = "0.0"
            ws.cell(i, 8, f'=IF(C{i}="baseline","-",IF(E{i}<G{i},"Yes","No"))')
        ws.conditional_formatting.add(f"H5:H{end}", CellIsRule(operator="equal", formula=['"Yes"'], fill=PatternFill("solid", fgColor="C6EFCE")))
        ws.conditional_formatting.add(f"H5:H{end}", CellIsRule(operator="equal", formula=['"No"'], fill=PatternFill("solid", fgColor="FFC7CE")))
    _style_body(ws, 5)
    _widths(ws, {"A": 11, "B": 22, "C": 10, "D": 15, "E": 10, "F": 13, "G": 17, "H": 19})

    # --- Hourly NAQI (7d)
    ws = wb.create_sheet("Hourly NAQI (7d)")
    _title(ws, "Hourly NAQI, last 7 days (IST)", "Observed hours only.")
    if not hourly.empty:
        hourly["ts_ist"] = hourly["ts_utc"] + IST
        piv = hourly.pivot_table(index="ts_ist", columns="city_name", values="naqi").sort_index()
        _header(ws, 4, ["Hour (IST)", *piv.columns])
        for i, (ts, vals) in enumerate(piv.iterrows(), start=5):
            ws.cell(i, 1, ts.to_pydatetime()).number_format = "dd-mmm hh:mm"
            for j, v in enumerate(vals, start=2):
                if pd.notna(v):
                    ws.cell(i, j, round(float(v))).number_format = "0"
        end = 4 + len(piv)
        chart = LineChart()
        chart.title = "NAQI by city (IST hours)"
        chart.y_axis.title = "NAQI"
        chart.x_axis.title = "Hour"
        chart.height, chart.width = 9, 22
        chart.add_data(Reference(ws, min_col=2, max_col=1 + len(piv.columns), min_row=4, max_row=end), titles_from_data=True)
        chart.set_categories(Reference(ws, min_col=1, min_row=5, max_row=end))
        chart.x_axis.number_format = "dd-mmm"
        chart.x_axis.tickLblSkip = 24
        chart.roundedCorners = False
        chart.legend.overlay = False
        chart.title.overlay = False
        chart.x_axis.title.overlay = False
        chart.y_axis.title.overlay = False
        chart.x_axis.delete = False
        chart.y_axis.delete = False
        ws.add_chart(chart, f"{get_column_letter(len(piv.columns) + 3)}4")
        _widths(ws, {"A": 14})
        ws.freeze_panes = "B5"
    _style_body(ws, 5)

    # --- Forecast vs Actual
    ws = wb.create_sheet("Forecast vs Actual")
    _title(ws, "24h-ahead forecasts vs what happened (last 7 days)", "Error and band-hit columns are Excel formulas.")
    _header(ws, 4, ["City", "Target hour (IST)", "Model / baseline", "Forecast NAQI", "Actual NAQI", "Error (forecast - actual)", "Abs error", "Forecast band", "Actual band", "Band hit?"])
    for i, r in enumerate(fva.itertuples(), start=5):
        ws.cell(i, 1, r.city_name)
        ws.cell(i, 2, (pd.Timestamp(r.target_time) + IST).to_pydatetime()).number_format = "dd-mmm hh:mm"
        ws.cell(i, 3, r.model_name)
        ws.cell(i, 4, round(float(r.predicted_naqi), 1)).number_format = "0"
        ws.cell(i, 5, round(float(r.actual_naqi), 1)).number_format = "0"
        ws.cell(i, 6, f"=D{i}-E{i}").number_format = "+0;-0;0"
        ws.cell(i, 7, f"=ABS(F{i})").number_format = "0"
        ws.cell(i, 8, r.predicted_band)
        ws.cell(i, 9, r.actual_band)
        ws.cell(i, 10, f'=IF(H{i}=I{i},1,0)')
    _style_body(ws, 5)
    _widths(ws, {"A": 12, "B": 16, "C": 20, "D": 13, "E": 12, "F": 14, "G": 10, "H": 13, "I": 13, "J": 10})
    ws.freeze_panes = "A5"

    # --- Pipeline Runs
    ws = wb.create_sheet("Pipeline Runs")
    _title(ws, "Last 50 pipeline runs", "From the pipeline_run table.")
    _header(ws, 4, ["Job", "Status", "Started (IST)", "Finished (IST)", "Rows written"])
    for i, r in enumerate(runs.itertuples(), start=5):
        ws.cell(i, 1, r.job_name)
        st = ws.cell(i, 2, r.status)
        if r.status == "failed":
            st.fill = PatternFill("solid", fgColor="FFC7CE")
        ws.cell(i, 3, (r.started_at + IST).to_pydatetime() if pd.notna(r.started_at) else None).number_format = "dd-mmm hh:mm"
        ws.cell(i, 4, (r.finished_at + IST).to_pydatetime() if pd.notna(r.finished_at) else None).number_format = "dd-mmm hh:mm"
        ws.cell(i, 5, int(r.rows_written or 0)).number_format = "#,##0"
    _style_body(ws, 5)
    _widths(ws, {"A": 18, "B": 18, "C": 15, "D": 15, "E": 13})

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = path or config.REPORTS_DIR / f"aqi_report_{(pd.Timestamp(now) + IST):%Y-%m-%d}.xlsx"
    wb.save(path)
    return path


def run():
    with db.track_run("report_excel") as r:
        path = build()
        r.details = {"path": str(path)}
    return path


if __name__ == "__main__":
    print(f"report saved: {run()}")
