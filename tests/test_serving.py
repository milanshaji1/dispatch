"""The live forecast must see the same kind of row the model was trained on.

Until December 2026 it did not. The warehouse ended with a one-interval
"today" (see test_db), and the serving code read that row as yesterday: the
model was told SA1's previous-day peak was $33 when it was $129. Runs that
started on time also produced two rows per region for the same date.
"""
import pandas as pd
import pytest
from conftest import LAST_DAY

from dispatch import db
from dispatch.config import REGIONS
from dispatch.models import train
from dispatch.models.features import build_features, load_daily

TARGET = (LAST_DAY + pd.Timedelta(days=1)).date()


def daily_value(region: str, day, column: str) -> float:
    con = db.connect(read_only=True)
    try:
        return con.execute(
            f"SELECT {column} FROM daily WHERE region=? AND date=?", [region, day]
        ).fetchone()[0]
    finally:
        con.close()


def test_serving_row_uses_the_whole_of_yesterday(warehouse):
    feats = build_features(load_daily(TARGET))
    row = feats[(feats["region"] == "SA1") & (feats["date"] == pd.Timestamp(TARGET))]
    assert row["max_rrp_lag1"].item() == daily_value("SA1", LAST_DAY.date(), "max_rrp")
    assert row["max_demand_lag1"].item() == daily_value("SA1", LAST_DAY.date(), "max_demand")


def test_one_forecast_per_region(warehouse):
    model, cols = train.train_full(save=False)
    forecast = train.predict(model, cols, TARGET)
    assert sorted(forecast["region"]) == sorted(REGIONS)
    assert set(forecast["target_date"].dt.date) == {TARGET}
    assert forecast["spike_probability"].between(0, 1).all()


def test_forecast_ignores_anything_from_the_target_day_on(warehouse):
    """Asking about a past date must not leak that date's own prices."""
    past = (LAST_DAY - pd.Timedelta(days=5)).date()
    frame = load_daily(past)
    assert frame["date"].max() == pd.Timestamp(past)
    target_rows = frame[frame["date"] == pd.Timestamp(past)]
    assert len(target_rows) == len(REGIONS)
    assert target_rows["max_rrp"].isna().all()
    assert target_rows["tmax"].notna().all()


def test_part_published_day_is_left_out(warehouse):
    con = db.connect()
    con.execute(
        "UPDATE daily SET n_intervals = 40, max_rrp = 9999 WHERE date = ?", [LAST_DAY.date()]
    )
    con.close()
    feats = build_features(load_daily(TARGET))
    row = feats[(feats["region"] == "SA1") & (feats["date"] == pd.Timestamp(TARGET))]
    assert row["max_rrp_lag1"].item() != 9999


def test_duplicate_region_days_are_refused():
    day = pd.Timestamp("2026-01-01")
    twice = pd.DataFrame({"region": ["SA1", "SA1"], "date": [day, day], "max_rrp": [50.0, 60.0]})
    with pytest.raises(ValueError, match="duplicate"):
        build_features(twice)


def test_forecast_says_how_fresh_its_data_was(warehouse):
    model, cols = train.train_full(save=False)
    forecast = train.predict(model, cols, TARGET)
    assert set(forecast["data_through"].dt.date) == {LAST_DAY.date()}
