"""Downloads: what to trust from the cache, what to retry, and what day it is."""
import json
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from dispatch import config
from dispatch.config import REGIONS
from dispatch.ingest import aemo, http, weather


def month_csv(yyyymm: str, region: str, closed: bool = True) -> str:
    """The first and last rows of a month's file, in AEMO's layout."""
    month = pd.Period(yyyymm, "M")
    last = (month + 1).start_time if closed else month.start_time + pd.Timedelta(days=9)
    stamps = [month.start_time + pd.Timedelta(minutes=5), last]
    rows = [f"{region},{t:%Y/%m/%d %H:%M:%S},5000.0,60.0,TRADE" for t in stamps]
    return "\n".join(["REGION,SETTLEMENTDATE,TOTALDEMAND,RRP,PERIODTYPE", *rows])


def response(status: int = 200, text: str = "") -> requests.Response:
    r = requests.Response()
    r.status_code, r._content = status, text.encode()
    return r


@pytest.fixture
def aemo_site(tmp_path, monkeypatch):
    """A fake AEMO where December 2026 is still open. Returns the months requested."""
    monkeypatch.setattr(aemo, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(aemo, "PARQUET_DIR", tmp_path / "parquet")
    requested = []

    def get(url, params=None, timeout=None):
        yyyymm, region = url.removesuffix(".csv").split("_")[-2:]
        requested.append(yyyymm)
        if yyyymm > "202612":
            return response(404)
        return response(200, month_csv(yyyymm, region, closed=yyyymm < "202612"))

    monkeypatch.setattr(http.requests, "get", get)
    return requested


def test_only_open_months_are_downloaded_again(aemo_site):
    aemo.ingest_prices(since="202610", today=date(2026, 12, 25))
    assert sorted(set(aemo_site)) == ["202610", "202611", "202612"]
    aemo_site.clear()
    prices = aemo.ingest_prices(since="202610", today=date(2026, 12, 25))
    assert set(aemo_site) == {"202612"}
    assert len(prices) == 3 * len(REGIONS) * 2


def test_history_starts_at_a_fixed_month():
    """A sliding window would give every later clone a different backtest."""
    months = aemo.month_list(today=date(2026, 12, 25))
    assert (months[0], months[-1], len(months)) == ("202407", "202612", 30)


def test_a_month_cached_before_it_closed_is_downloaded_again(aemo_site):
    """The old rule trusted any cached month but the current one, so the last
    days of a month went missing if nothing ran between its end and the 1st."""
    stale = aemo.RAW_DIR / "PRICE_AND_DEMAND_202611_SA1.csv"
    stale.parent.mkdir(parents=True)
    stale.write_text(month_csv("202611", "SA1", closed=False))
    df = aemo.fetch_month("SA1", "202611")
    assert aemo_site == ["202611"]
    assert df["SETTLEMENTDATE"].max() == "2026/12/01 00:00:00"


def test_a_month_aemo_has_not_started_is_skipped(aemo_site):
    prices = aemo.ingest_prices(since="202612", today=date(2027, 1, 1))
    assert prices["settlement_ts"].max() < pd.Timestamp("2027-01-01")


def test_dropped_connections_and_server_errors_are_retried(monkeypatch):
    replies = [requests.ConnectionError("dropped"), response(503), response(200, "ok")]

    def get(*_, **__):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(http.requests, "get", get)
    monkeypatch.setattr(http.time, "sleep", lambda _: None)
    assert http.get_with_retry("https://example.test").text == "ok"


def test_a_404_is_not_retried(monkeypatch):
    calls = []
    monkeypatch.setattr(http.requests, "get", lambda *_, **__: calls.append(1) or response(404))
    assert http.get_with_retry("https://example.test").status_code == 404
    assert len(calls) == 1


def test_an_outage_is_raised_after_the_last_attempt(monkeypatch):
    def get(*_, **__):
        raise requests.Timeout("slow")

    monkeypatch.setattr(http.requests, "get", get)
    monkeypatch.setattr(http.time, "sleep", lambda _: None)
    with pytest.raises(requests.Timeout):
        http.get_with_retry("https://example.test", attempts=2)


def test_the_nem_day_starts_at_2pm_utc(monkeypatch):
    """CI runs on UTC. Late on 31 December there, the NEM is already in January."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 31, 14, 30, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(config, "datetime", Clock)
    assert config.nem_today() == date(2027, 1, 1)


TODAY = date(2026, 12, 25)


@pytest.fixture
def weather_site(tmp_path, monkeypatch):
    """A fake Open-Meteo. Add a host to `down` to take it offline."""
    monkeypatch.setattr(weather, "PARQUET_DIR", tmp_path)
    monkeypatch.setattr(http.time, "sleep", lambda _: None)
    site = SimpleNamespace(down=set(), requests=[])

    def get(url, params=None, timeout=None):
        site.requests.append(url)
        if any(host in url for host in site.down):
            raise requests.Timeout("slow")
        if "archive" in url:
            first, last = (date.fromisoformat(params[k]) for k in ("start_date", "end_date"))
        else:
            first = TODAY - timedelta(days=params["past_days"])
            last = TODAY + timedelta(days=params["forecast_days"] - 1)
        days = [str(d.date()) for d in pd.date_range(first, last)]
        places = [
            {"daily": {"time": days, "temperature_2m_max": [30 + i] * len(days),
                       "temperature_2m_min": [20 + i] * len(days)}}
            for i, _ in enumerate(params["latitude"].split(","))
        ]
        return response(200, json.dumps(places))

    monkeypatch.setattr(http.requests, "get", get)
    return site


def test_two_requests_cover_every_city_and_day(weather_site):
    df = weather.ingest_weather(since="202612", today=TODAY)
    assert len(weather_site.requests) == 2
    assert len(df) == 27 * len(REGIONS)  # 1 to 27 December, with no gap at the join
    assert df.groupby("region")["tmax"].unique().map(list).to_dict() == {
        region: [30 + i] for i, region in enumerate(REGIONS)
    }


@pytest.mark.parametrize(("down", "first_day"), [("archive", 18), ("//api.open", 1)])
def test_one_weather_outage_does_not_stop_the_run(weather_site, down, first_day):
    """11 November 2026 lost its run to a slow reply from the archive."""
    weather_site.down.add(down)
    df = weather.ingest_weather(since="202612", today=TODAY)
    assert set(df["region"]) == set(REGIONS)
    assert df["date"].min() == pd.Timestamp(2026, 12, first_day)
