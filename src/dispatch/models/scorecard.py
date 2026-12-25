"""Keep the live forecasts honest: log each one, then score it once the day is over.

`reports/forecasts.csv` is committed every morning, so git shows each forecast
was made before the outcome was known. The first forecast for a day stands;
a rerun never replaces it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dispatch.config import REPORTS_DIR
from dispatch.models.backtest import metrics
from dispatch.models.features import build_features, load_daily

FORECAST_LOG = REPORTS_DIR / "forecasts.csv"
# What the first version issued, before its one-interval "yesterday" was fixed.
# Recovered from the workflow logs, so it starts on 26 September 2026.
FIRST_VERSION_LOG = REPORTS_DIR / "forecasts_first_version.csv"
SCORECARD = REPORTS_DIR / "scorecard.json"

DATE_COLUMNS = ["target_date", "data_through", "generated_at"]
COLUMNS = ["target_date", "region", "spike_probability", "tmax_forecast",
           "data_through", "generated_at"]


def load_log(path: Path = FORECAST_LOG) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, parse_dates=DATE_COLUMNS)


def record_forecast(forecast: pd.DataFrame, path: Path = FORECAST_LOG) -> pd.DataFrame:
    """Add a forecast to the log unless that day already has one. Returns the log."""
    log = load_log(path)
    fresh = forecast[~forecast["target_date"].isin(log["target_date"])]
    if len(fresh):
        fresh = fresh.assign(spike_probability=fresh["spike_probability"].round(5))
        log = pd.concat([log, fresh[COLUMNS]], ignore_index=True) if len(log) else fresh[COLUMNS]
        path.parent.mkdir(parents=True, exist_ok=True)
        log.sort_values(["target_date", "region"]).to_csv(path, index=False)
    return load_log(path)


def score(log: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Compare logged forecasts with what happened, next to 7-day persistence.

    A region forecast more than once for a day counts once, at the average.
    """
    log = log.groupby(["target_date", "region"], as_index=False)["spike_probability"].mean()
    actual = build_features(daily)[["region", "date", "spike", "spike_roll7_mean"]]
    joined = log.merge(actual, left_on=["region", "target_date"], right_on=["region", "date"])
    y = joined["spike"].to_numpy()
    result = {
        "n_region_days": len(joined),
        "n_spike_days": int(y.sum()) if len(joined) else 0,
        "window": None,
        "mean_forecast": None,
        "model": None,
        "persistence_7d": None,
    }
    if len(joined):
        result["window"] = f"{joined['date'].min().date()} .. {joined['date'].max().date()}"
        result["mean_forecast"] = float(joined["spike_probability"].mean())
    if 0 < result["n_spike_days"] < len(joined):  # ranking metrics need both outcomes
        result["model"] = metrics(y, joined["spike_probability"].to_numpy())
        result["persistence_7d"] = metrics(y, joined["spike_roll7_mean"].fillna(0).to_numpy())
    return result


def main() -> None:
    daily = load_daily()
    result = {
        "live": score(load_log(), daily),
        "first_version": score(load_log(FIRST_VERSION_LOG), daily),
    }
    SCORECARD.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
