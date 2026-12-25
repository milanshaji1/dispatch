"""One retry policy for both data sources."""
from __future__ import annotations

import logging
import time

import requests

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


def get_with_retry(
    url: str, params: dict | None = None, attempts: int = 4, timeout: int = 60
) -> requests.Response:
    """GET, retrying timeouts, dropped connections and server errors with backoff.

    Any other status comes straight back for the caller to judge: a 404 can
    simply mean the month hasn't started.
    """
    for i in range(attempts):
        last = i == attempts - 1
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code not in RETRY_STATUS or last:
                return resp
            problem = f"HTTP {resp.status_code}"
        except (requests.Timeout, requests.ConnectionError) as e:
            if last:
                raise
            problem = e
        wait = 5 * 2**i
        log.warning("%s failed (%s), retrying in %ss", url, problem, wait)
        time.sleep(wait)
    raise ValueError("attempts must be at least 1")
