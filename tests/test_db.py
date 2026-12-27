"""Warehouse rules: which day an interval belongs to, and what a query may touch."""
import duckdb
import pytest
from conftest import LAST_DAY, MIDNIGHT_SPIKE, MIDNIGHT_SPIKE_DAY, N_DAYS

from dispatch import db
from dispatch.config import REGIONS


def query(sql: str):
    con = db.connect(read_only=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_midnight_interval_belongs_to_the_day_it_closes(warehouse):
    """AEMO stamps the end of the interval: 00:00 on the 21st is 23:55-24:00 on the 20th."""
    spike_day = MIDNIGHT_SPIKE_DAY.date()
    ((max_rrp,),) = query(
        f"SELECT max_rrp FROM daily WHERE region='QLD1' AND date=DATE '{spike_day}'"
    )
    assert max_rrp == MIDNIGHT_SPIKE


def test_every_day_is_whole_and_no_phantom_day_follows(warehouse):
    """Grouping by the raw stamp left a one-interval 'today' at the end of the table."""
    rows = query("SELECT region, count(*), min(n_intervals), max(date) FROM daily GROUP BY 1")
    assert {r for r, *_ in rows} == set(REGIONS)
    for _, n_days, fewest, last in rows:
        assert (n_days, fewest, last) == (N_DAYS, 288, LAST_DAY.date())


def test_prices_carry_the_nem_date(warehouse):
    ((stamp_day, nem_day),) = query(
        "SELECT CAST(settlement_ts AS DATE), nem_date FROM prices "
        f"WHERE region='QLD1' AND rrp={MIDNIGHT_SPIKE}"
    )
    assert (stamp_day - nem_day).days == 1


@pytest.mark.parametrize("reader", ["read_text", "read_csv", "read_blob"])
def test_queries_cannot_read_files(warehouse, reader):
    """Read-only stops writes, not reads: on a CI runner a file read could expose secrets."""
    secret = warehouse / "secret.csv"
    secret.write_text("key\nsk-not-a-real-key\n")
    with pytest.raises(duckdb.Error):
        query(f"SELECT * FROM {reader}('{secret}')")
