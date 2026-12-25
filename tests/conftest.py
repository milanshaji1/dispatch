"""A small synthetic warehouse, so the gates are tested on every push.

Prices follow AEMO's layout exactly: each row is stamped with the END of its
5-minute interval, so a month runs from 00:05 on the 1st to 00:00 on the 1st
of the next month.
"""
import shutil

import numpy as np
import pandas as pd
import pytest

from dispatch import db
from dispatch.config import REGIONS

FIRST_DAY = pd.Timestamp("2026-01-01")
N_DAYS = 45
LAST_DAY = FIRST_DAY + pd.Timedelta(days=N_DAYS - 1)

# A spike in the last interval of 20 January is stamped 00:00 on the 21st.
MIDNIGHT_SPIKE_DAY = pd.Timestamp("2026-01-20")
MIDNIGHT_SPIKE = 1234.5


def synthetic_prices(n_days: int = N_DAYS) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    stamps = pd.date_range(
        FIRST_DAY + pd.Timedelta(minutes=5), periods=288 * n_days, freq="5min"
    )
    frames = []
    for i, region in enumerate(REGIONS):
        rrp = 60.0 + 5 * i + rng.normal(0, 4, len(stamps))
        # A few evening spikes per region, so the label has both classes.
        for day in rng.choice(np.arange(2, n_days), size=8, replace=False):
            rrp[288 * day + 220 : 288 * day + 223] = 900.0 + 100 * i
        frames.append(
            pd.DataFrame(
                {
                    "region": region,
                    "settlement_ts": stamps,
                    "demand_mw": 5000.0 + 500 * i + rng.normal(0, 50, len(stamps)),
                    "rrp": rrp.round(2),
                }
            )
        )
    prices = pd.concat(frames, ignore_index=True)
    closing = MIDNIGHT_SPIKE_DAY + pd.Timedelta(days=1)
    prices.loc[
        (prices["region"] == "QLD1") & (prices["settlement_ts"] == closing), "rrp"
    ] = MIDNIGHT_SPIKE
    return prices


def synthetic_weather(n_days: int = N_DAYS) -> pd.DataFrame:
    """Runs three days past the prices, as the live forecast does."""
    rng = np.random.default_rng(12)
    days = pd.date_range(FIRST_DAY, periods=n_days + 3, freq="D")
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "region": region,
                    "date": days,
                    "tmax": (28 + rng.normal(0, 3, len(days))).round(1),
                    "tmin": (17 + rng.normal(0, 2, len(days))).round(1),
                }
            )
            for region in REGIONS
        ],
        ignore_index=True,
    )


@pytest.fixture(scope="session")
def built_warehouse(tmp_path_factory):
    """Built once per run; tests work on copies."""
    folder = tmp_path_factory.mktemp("warehouse")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(db, "DB_PATH", folder / "test.duckdb")
        mp.setattr(db, "PARQUET_DIR", folder)
        synthetic_prices().to_parquet(folder / "prices.parquet", index=False)
        synthetic_weather().to_parquet(folder / "weather.parquet", index=False)
        db.rebuild()
    return folder


@pytest.fixture
def warehouse(built_warehouse, tmp_path, monkeypatch):
    """A private copy of the synthetic warehouse; returns its folder."""
    folder = tmp_path / "warehouse"
    shutil.copytree(built_warehouse, folder)
    monkeypatch.setattr(db, "DB_PATH", folder / "test.duckdb")
    monkeypatch.setattr(db, "PARQUET_DIR", folder)
    return folder
