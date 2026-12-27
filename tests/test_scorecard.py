"""Live forecasts are logged before the day happens and scored after it."""
import pandas as pd
import pytest
from conftest import LAST_DAY

from dispatch import db
from dispatch.config import REGIONS
from dispatch.models import train
from dispatch.models.features import load_daily
from dispatch.models.scorecard import (
    FIRST_VERSION_LOG,
    load_log,
    record_forecast,
    score,
)


def forecast_for(day, probability: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": list(REGIONS),
            "target_date": pd.Timestamp(day),
            "spike_probability": probability,
            "tmax_forecast": 30.0,
            "data_through": pd.Timestamp(day) - pd.Timedelta(days=1),
            "generated_at": pd.Timestamp(day),
        }
    )


def test_first_forecast_for_a_day_stands(tmp_path):
    """A rerun must not quietly replace a forecast that has been published."""
    log = tmp_path / "forecasts.csv"
    record_forecast(forecast_for("2026-02-01", 0.10), log)
    record_forecast(forecast_for("2026-02-01", 0.99), log)
    record_forecast(forecast_for("2026-02-02", 0.20), log)
    saved = load_log(log)
    assert len(saved) == 2 * len(REGIONS)
    assert set(saved.loc[saved["target_date"] == "2026-02-01", "spike_probability"]) == {0.10}


def test_days_without_an_outcome_are_not_scored(warehouse, tmp_path):
    log = tmp_path / "forecasts.csv"
    for offset in (-1, 0, 1):  # the last one has not happened yet
        record_forecast(forecast_for(LAST_DAY + pd.Timedelta(days=offset), 0.1), log)
    result = score(load_log(log), load_daily())
    assert result["n_region_days"] == 2 * len(REGIONS)
    assert result["window"] == f"{(LAST_DAY - pd.Timedelta(days=1)).date()} .. {LAST_DAY.date()}"


def test_score_compares_against_persistence(warehouse, tmp_path):
    log = tmp_path / "forecasts.csv"
    for offset in range(-10, 1):
        record_forecast(forecast_for(LAST_DAY + pd.Timedelta(days=offset), 0.1), log)
    result = score(load_log(log), load_daily())
    assert result["n_spike_days"] > 0
    assert {"recall_at_20pct", "pr_auc", "brier"} <= set(result["model"])
    assert {"recall_at_20pct", "pr_auc", "brier"} <= set(result["persistence_7d"])


def test_a_region_forecast_twice_in_a_day_counts_once(warehouse, tmp_path):
    """The first version's runs could store two rows a region."""
    log = pd.concat([forecast_for(LAST_DAY, 0.1), forecast_for(LAST_DAY, 0.3)])
    result = score(log, load_daily())
    assert result["n_region_days"] == len(REGIONS)
    assert result["mean_forecast"] == pytest.approx(0.2)


def test_empty_log_scores_to_nothing(warehouse, tmp_path):
    result = score(load_log(tmp_path / "missing.csv"), load_daily())
    assert result["n_region_days"] == 0
    assert result["model"] is None


def test_warehouse_table_matches_the_log(warehouse, tmp_path, monkeypatch):
    """The brief cites `forecasts`, so it has to hold exactly what was logged."""
    log = tmp_path / "forecasts.csv"
    record_forecast(forecast_for("2026-02-15", 0.10), log)
    record_forecast(forecast_for("2026-02-15", 0.99), log)
    train.publish_forecasts(load_log(log))
    con = db.connect(read_only=True)
    rows = con.execute("SELECT count(*), max(spike_probability) FROM forecasts").fetchone()
    con.close()
    assert rows == (len(REGIONS), 0.10)


def test_the_first_versions_forecasts_can_be_scored():
    """Recovered from the workflow logs before they expired; `make score` reads them."""
    log = load_log(FIRST_VERSION_LOG)
    assert len(log) == 545
    assert set(log["region"]) == set(REGIONS)
