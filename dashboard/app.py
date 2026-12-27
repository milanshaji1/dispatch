"""Dispatch dashboard: spike risk, prices, the daily brief and how the model scores.

Reads only what the daily run commits to reports/, so it needs no database and
can be hosted straight from the repo.
"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dispatch.config import BRIEFS_DIR, EVALS_DIR, REPORTS_DIR

BASELINES = {
    "lightgbm": "Dispatch",
    "model": "Dispatch",
    "climatological": "Climatology",
    "persistence_7d": "7-day persistence",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def price_chart(daily: pd.DataFrame, column: str, **y):
    return (
        alt.Chart(daily)
        .mark_line()
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y(f"{column}:Q", title="AUD/MWh", **y),
            color=alt.Color("region:N", title=None),
            tooltip=["region", "date:T", alt.Tooltip(f"{column}:Q", format=",.0f")],
        )
        .properties(height=300)
    )


def show_results(title: str, window: str, spikes: int, days: int, result: dict) -> None:
    st.caption(f"{title}: {window.replace(' .. ', ' to ')}, {spikes} spikes in {days} region-days")
    scores = {name: result[key] for key, name in BASELINES.items() if result.get(key)}
    st.dataframe(pd.DataFrame(scores).T.round(3))


st.set_page_config(page_title="Dispatch", page_icon="⚡", layout="wide")
st.title("⚡ Dispatch: a daily brief on Australia's electricity market")
tab_market, tab_brief, tab_results = st.tabs(["Market and spike risk", "Daily brief", "Results"])

with tab_market:
    st.subheader("Chance that any 5-minute price reaches \\$300/MWh")
    log = REPORTS_DIR / "forecasts.csv"
    if log.exists():
        forecasts = pd.read_csv(log, parse_dates=["target_date"])
        today = forecasts[forecasts["target_date"] == forecasts["target_date"].max()]
        st.caption(f"Forecast for {today['target_date'].iloc[0]:%A %d %B %Y}")
        for tile, row in zip(st.columns(len(today)), today.itertuples()):
            tile.metric(row.region, f"{row.spike_probability:.0%}")
    else:
        st.info("The first forecast appears after the next daily run.")

    daily = pd.read_csv(REPORTS_DIR / "daily.csv", parse_dates=["date"])
    st.subheader("Average price each day, last 60 days")
    st.altair_chart(price_chart(daily, "avg_rrp"), width="stretch")
    st.subheader("Highest 5-minute price each day")
    # Evenly spaced up to about 100, then a log scale. The gridline at 300 is the spike threshold.
    peaks = price_chart(
        daily,
        "max_rrp",
        scale=alt.Scale(type="symlog", constant=100),
        axis=alt.Axis(values=[0, 100, 300, 1000, 3000, 10000, 20000]),
    )
    st.altair_chart(peaks, width="stretch")

with tab_brief:
    # Streamlit sets text between two dollar signs as a formula.
    st.markdown((BRIEFS_DIR / "latest.md").read_text().replace("$", "\\$"))
    st.caption("Every query behind these figures is in the repo, under reports/evidence.")

with tab_results:
    st.subheader("Spike model against its baselines")
    for title, name in {
        "Backtest, refit monthly": "backtest_results.json",
        "Forward test since launch, refit daily": "forward_test.json",
    }.items():
        r = read_json(REPORTS_DIR / name)
        show_results(title, r["test_window"], r["n_spike_days"], r["n_test_days"], r)
    live = read_json(REPORTS_DIR / "scorecard.json").get("live", {})
    if live.get("model"):
        show_results(
            "Forecasts as issued", live["window"], live["n_spike_days"], live["n_region_days"], live
        )

    st.subheader("LLM analyst on 30 questions with known answers")
    evals = read_json(EVALS_DIR / "results.json")
    summary = evals["summary"]
    tiles = st.columns(3)
    tiles[0].metric("Correct", f"{summary['n_correct']}/{summary['n_questions']}")
    tiles[1].metric("Model", summary["model"])
    tiles[2].metric("Cost of the run", f"${summary['total_cost_usd']:.2f}")
    st.dataframe(pd.DataFrame(evals["results"]), width="stretch")
