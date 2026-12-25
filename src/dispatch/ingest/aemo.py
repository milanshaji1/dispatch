"""Download AEMO 5-minute price & demand data (public, no API key).

AEMO publishes one CSV per region per month at a stable URL and refreshes the
open month just after midnight. A closed month never changes, so it is read
from data/raw once the cached copy holds the month's last interval.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from dispatch.config import (
    AEMO_PD_URL,
    PARQUET_DIR,
    RAW_DIR,
    REGIONS,
    START_MONTH,
    nem_today,
)
from dispatch.ingest.http import get_with_retry

log = logging.getLogger(__name__)

DOWNLOADS_AT_ONCE = 5


def month_list(since: str = START_MONTH, today: date | None = None) -> list[str]:
    """Every yyyymm from `since` to the current month."""
    months = pd.period_range(pd.Period(since, "M"), pd.Period(today or nem_today(), "M"))
    return [m.strftime("%Y%m") for m in months]


def _is_closed(df: pd.DataFrame, yyyymm: str) -> bool:
    """A month ends with the interval stamped 00:00 on the 1st of the next."""
    last_interval = (pd.Period(yyyymm, "M") + 1).start_time
    return df["SETTLEMENTDATE"].max() == last_interval.strftime("%Y/%m/%d %H:%M:%S")


def fetch_month(region: str, yyyymm: str) -> pd.DataFrame | None:
    """One region-month, from the cache if that copy is final."""
    dest = RAW_DIR / f"PRICE_AND_DEMAND_{yyyymm}_{region}.csv"
    if dest.exists():
        cached = pd.read_csv(dest)
        if _is_closed(cached, yyyymm):
            return cached
    resp = get_with_retry(AEMO_PD_URL.format(yyyymm=yyyymm, region=region))
    if resp.status_code == 404:
        log.warning("No file for %s %s", region, yyyymm)
        return None
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    return pd.read_csv(dest)


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw AEMO frame: parse timestamps, keep trading intervals, rename."""
    df = df.rename(
        columns={
            "REGION": "region",
            "SETTLEMENTDATE": "settlement_ts",
            "TOTALDEMAND": "demand_mw",
            "RRP": "rrp",
            "PERIODTYPE": "period_type",
        }
    )
    # Timestamps are NEM time (AEST, UTC+10, no DST); keep naive-local.
    df["settlement_ts"] = pd.to_datetime(df["settlement_ts"], format="%Y/%m/%d %H:%M:%S")
    df = df[df["period_type"] == "TRADE"].drop(columns=["period_type"])
    return df.drop_duplicates(subset=["region", "settlement_ts"])


def ingest_prices(since: str = START_MONTH, today: date | None = None) -> pd.DataFrame:
    """Download all region-months, normalise, and write partitioned parquet."""
    jobs = [(region, m) for m in month_list(since, today) for region in REGIONS]
    with ThreadPoolExecutor(DOWNLOADS_AT_ONCE) as pool:
        files = pool.map(lambda job: fetch_month(*job), jobs)
        frames = [normalise(df) for df in files if df is not None and len(df)]
    prices = pd.concat(frames, ignore_index=True).sort_values(["region", "settlement_ts"])
    out = PARQUET_DIR / "prices.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(out, index=False)
    log.info("Wrote %s rows to %s", len(prices), out)
    return prices
