"""Data-quality gates: run after ingestion, fail loudly on bad data.

These are the checks a production pipeline would run before letting anything
downstream (model, analyst) touch the warehouse.
"""
from datetime import timedelta

import duckdb
import pytest

from dispatch.config import DB_PATH, MIN_INTERVALS, REGIONS, nem_today


@pytest.fixture(scope="module")
def con():
    if not DB_PATH.exists():
        pytest.skip("warehouse not built yet - run `make ingest` first")
    c = duckdb.connect(str(DB_PATH), read_only=True)
    yield c
    c.close()


def test_all_regions_present(con):
    regions = {r for (r,) in con.execute("SELECT DISTINCT region FROM prices").fetchall()}
    assert regions == set(REGIONS)


def test_no_duplicate_intervals(con):
    dupes = con.execute(
        "SELECT count(*) FROM (SELECT region, settlement_ts FROM prices "
        "GROUP BY 1, 2 HAVING count(*) > 1)"
    ).fetchone()[0]
    assert dupes == 0


def test_timestamps_on_5min_grid(con):
    off_grid = con.execute(
        "SELECT count(*) FROM prices WHERE minute(settlement_ts) % 5 != 0 "
        "OR second(settlement_ts) != 0"
    ).fetchone()[0]
    assert off_grid == 0


def test_every_past_day_is_complete(con):
    """Only the latest day may still be filling up."""
    short = con.execute(
        "SELECT region, date, n_intervals FROM daily WHERE n_intervals < ? "
        "AND date < (SELECT max(date) FROM daily)",
        [MIN_INTERVALS],
    ).fetchall()
    assert not short, f"short days: {short[:5]}"


def test_no_day_is_missing(con):
    """The lag features count rows, so a missing day would shift every lag after it."""
    missing = con.execute(
        "SELECT region, date_diff('day', min(date), max(date)) + 1 - count(*) AS n "
        "FROM daily GROUP BY region HAVING n > 0"
    ).fetchall()
    assert not missing, f"missing days: {missing}"


def test_prices_within_market_bounds(con):
    """The floor is -$1,000/MWh. The cap rises every July ($23,200 in 2026-27), so
    the limit leaves room: it is here to catch corrupt data, not a new cap."""
    lo, hi = con.execute("SELECT min(rrp), max(rrp) FROM prices").fetchone()
    assert lo >= -1100
    assert hi <= 40000


def test_demand_plausible(con):
    """SA1 grid demand legitimately goes NEGATIVE when rooftop solar exceeds
    underlying demand - a real feature of the modern NEM, not corruption."""
    lo, hi = con.execute("SELECT min(demand_mw), max(demand_mw) FROM prices").fetchone()
    assert lo > -2000  # deepest observed SA1 minimum is a few hundred MW negative
    assert hi < 20000  # NSW peaks ~14-15 GW; anything above 20 GW is corrupt


def test_negative_demand_only_in_solar_heavy_regions(con):
    regions = {
        r for (r,) in con.execute(
            "SELECT DISTINCT region FROM prices WHERE demand_mw < 0"
        ).fetchall()
    }
    assert regions <= {"SA1", "VIC1"}, f"unexpected negative demand in {regions}"


def test_data_is_fresh(con):
    """Latest settlement should be within the last 3 days (AEMO publishes daily)."""
    latest = con.execute("SELECT max(nem_date) FROM prices").fetchone()[0]
    assert latest >= nem_today() - timedelta(days=3)


def test_weather_covers_all_regions_recently(con):
    """Archive data lags ~5-6 days and the forecast API can be down, so the
    gate checks weather exists within the last 10 days rather than daily."""
    rows = con.execute(
        "SELECT region, max(date) FROM weather GROUP BY region"
    ).fetchall()
    stale = {r for r, latest in rows if latest.date() < nem_today() - timedelta(days=10)}
    assert not stale, f"stale weather for {stale}"
    assert {r for r, _ in rows} == set(REGIONS)


def test_weather_temps_plausible(con):
    lo, hi = con.execute("SELECT min(tmin), max(tmax) FROM weather").fetchone()
    assert lo > -15 and hi < 55
