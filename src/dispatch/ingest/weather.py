"""Daily temperature history + forecasts per NEM region capital (Open-Meteo, free)."""
from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd
import requests

from dispatch.config import PARQUET_DIR, REGIONS, START_MONTH, nem_today
from dispatch.ingest.http import get_with_retry

log = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def fetch(url: str, **days: str | int) -> pd.DataFrame:
    """Daily highs and lows for every region's capital, in one request."""
    resp = get_with_retry(
        url,
        params={
            "latitude": ",".join(str(place["lat"]) for place in REGIONS.values()),
            "longitude": ",".join(str(place["lon"]) for place in REGIONS.values()),
            "daily": "temperature_2m_max,temperature_2m_min",
            "timezone": "Australia/Brisbane",  # AEST, matches NEM time
            **days,
        },
    )
    resp.raise_for_status()
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "region": region,
                    "date": pd.to_datetime(place["daily"]["time"]),
                    "tmax": place["daily"]["temperature_2m_max"],
                    "tmin": place["daily"]["temperature_2m_min"],
                }
            )
            for region, place in zip(REGIONS, resp.json(), strict=True)
        ]
    )


def ingest_weather(since: str = START_MONTH, today: date | None = None) -> pd.DataFrame:
    """The archive up to six days ago, joined to the live forecast.

    The archive runs about five days behind, so the forecast also supplies the
    past week, plus the days ahead that the spike model needs.
    """
    today = today or nem_today()
    first, last = pd.Period(since, "M").start_time.date(), today - timedelta(days=6)
    sources = {
        ARCHIVE_URL: {"start_date": first.isoformat(), "end_date": last.isoformat()},
        FORECAST_URL: {"past_days": 7, "forecast_days": 3},
    }
    frames = []
    for url, days in sources.items():
        try:
            frames.append(fetch(url, **days))
        except requests.RequestException as e:
            # The model copes with missing temperatures, so one source being
            # down costs some accuracy, not the day's brief.
            log.warning("No temperatures from %s (%s)", url, e)
    if not frames:
        raise RuntimeError("Both weather sources are down")
    weather = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["region", "date"], keep="last")
        .sort_values(["region", "date"], ignore_index=True)
        .dropna(subset=["tmax", "tmin"])
    )
    out = PARQUET_DIR / "weather.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    weather.to_parquet(out, index=False)
    log.info("Wrote %s weather rows to %s", len(weather), out)
    return weather
