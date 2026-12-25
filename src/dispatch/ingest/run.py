"""Ingestion entrypoint: python -m dispatch.ingest.run"""
from __future__ import annotations

import logging

from dispatch import db
from dispatch.ingest.aemo import ingest_prices
from dispatch.ingest.weather import ingest_weather

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def main() -> None:
    prices = ingest_prices()
    weather = ingest_weather()
    db.rebuild()
    db.export_recent()
    print(
        f"Ingest complete: {len(prices):,} price rows, "
        f"{len(weather):,} weather rows -> data/dispatch.duckdb"
    )


if __name__ == "__main__":
    main()
