"""DuckDB warehouse built from the parquet layer."""
from __future__ import annotations

from pathlib import Path

import duckdb

from dispatch.config import DB_PATH, PARQUET_DIR, REPORTS_DIR, SPIKE_THRESHOLD


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(DB_PATH), read_only=read_only)
    if read_only:
        # The analyst's SQL runs on these connections. Read-only stops writes,
        # but a plain SELECT can still open files and URLs (read_text, read_csv),
        # so shut that off as well.
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
    return con


def export_recent(path: Path = REPORTS_DIR / "daily.csv", days: int = 60) -> None:
    """The dashboard's data, committed each morning so it runs without a warehouse."""
    con = connect(read_only=True)
    recent = con.execute(
        "SELECT region, date, round(avg_rrp, 2) AS avg_rrp, round(max_rrp, 2) AS max_rrp "
        "FROM daily WHERE date > (SELECT max(date) FROM daily) - CAST(? AS INTEGER) "
        "ORDER BY date, region",
        [days],
    ).df()
    con.close()
    recent.to_csv(path, index=False)


def rebuild() -> None:
    """(Re)build warehouse tables from parquet. Cheap: full rebuild each run."""
    con = connect()
    con.execute(
        f"""
        -- AEMO stamps each interval with its END time, so 00:00 on the 2nd is
        -- the last five minutes of the 1st. nem_date is the day an interval
        -- falls in; grouping by the raw stamp puts that interval in the wrong day.
        CREATE OR REPLACE TABLE prices AS
        SELECT *, CAST(settlement_ts - INTERVAL 5 MINUTE AS DATE) AS nem_date
        FROM read_parquet('{PARQUET_DIR / "prices.parquet"}');

        CREATE OR REPLACE TABLE weather AS
        SELECT * FROM read_parquet('{PARQUET_DIR / "weather.parquet"}');

        -- One row per region-day: the granularity the model and analyst use.
        CREATE OR REPLACE TABLE daily AS
        SELECT
            region,
            nem_date                               AS date,
            avg(rrp)                               AS avg_rrp,
            max(rrp)                               AS max_rrp,
            min(rrp)                               AS min_rrp,
            quantile_cont(rrp, 0.5)                AS median_rrp,
            avg(demand_mw)                         AS avg_demand,
            max(demand_mw)                         AS max_demand,
            sum(CASE WHEN rrp >= {SPIKE_THRESHOLD} THEN 1 ELSE 0 END)  AS spike_intervals,
            sum(CASE WHEN rrp < 0   THEN 1 ELSE 0 END)   AS negative_intervals,
            count(*)                               AS n_intervals
        FROM prices
        GROUP BY region, nem_date
        ORDER BY region, date;
        """
    )
    con.close()
