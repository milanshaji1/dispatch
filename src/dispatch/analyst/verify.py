"""The gate between the LLM and publication.

The agent writes every figure as a {{value|SQL}} citation. Before a brief goes
out, each citation's query is re-run against the warehouse and must return the
claimed value at the precision it was written. Three more things block a brief:
a figure with no citation, a weekday that doesn't match its date, and a missing
section. This turns "trust the LLM" into "trust the database".

What it cannot check: that a query asks the right question, or numbers written
out as words. The published evidence file lists every query for that reason.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from dispatch import db
from dispatch.analyst.tools import is_safe_sql
from dispatch.config import REGIONS

CITATION_RE = re.compile(r"\{\{\s*([^|{}]+?)\s*\|\s*([^{}]+?)\s*\}\}")

SECTIONS = (
    "# NEM Daily Brief",
    "## Yesterday at a glance",
    "## Notable events",
    "## Today's spike outlook",
    "## Bottom line",
)

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")

_WEEKDAY = r"(?P<weekday>Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*"
_MONTH = r"(?P<month>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
_ISO = r"(?P<iso>\d{4}-\d{2}-\d{2})"

# "Saturday 14 February", "Saturday (2026-02-14)", "February 14 (Sat)", ...
_WEEKDAY_WITH_DATE = [
    re.compile(pattern)
    for when in (rf"{_DAY}\s+(?:of\s+)?{_MONTH}", rf"{_MONTH}\s+{_DAY}\b", _ISO)
    for pattern in (rf"\b{_WEEKDAY},?\s+\(?{when}", rf"\b{when}(?:,?\s+\d{{4}})?\s*\(\s*{_WEEKDAY}")
]

# Numbers that are not claims about the data: dates, region codes, and the
# fixed terms of the market (5-minute intervals, 288 a day, the $300 line).
_DAY_RANGE = r"\d{1,2}(?:st|nd|rd|th)?(?:\s?[-–]\s?\d{1,2}(?:st|nd|rd|th)?)?"
_MONTH_NAME = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
_NOT_A_CLAIM = re.compile(
    "|".join(
        [
            r"\b\d{4}-\d{2}-\d{2}\b",
            rf"\b{_DAY_RANGE}\s+(?:of\s+)?{_MONTH_NAME}\b(?:,?\s+\d{{4}})?",
            rf"\b{_MONTH_NAME}\s+(?:\d{{4}}|{_DAY_RANGE}\b(?:,?\s+\d{{4}})?)",
            r"\b\d{1,2}(?:st|nd|rd|th)\b",
            rf"\b(?:{'|'.join(REGIONS)})\b",
            r"\b(?:5-min(?:ute)?|24-hour|7-day|30-day)\b",
            r"(?<![\d.,-])(?:\$300|\$0|(?:300|0) (?:\$|AUD)/MWh|288|5 minutes?|24 hours)(?!\d|[.,]\d)",
            r"^\s*\d+\.\s",  # numbered lists
        ]
    ),
    re.MULTILINE,
)
_NUMBER = re.compile(
    r"\b\d{1,2}:\d{2}\b"  # clock times
    r"|\b\d{1,2}(?:[:.]\d{2})? ?[ap]m\b"
    r"|(?<![\w.])-?\$?\d[\d,]*(?:\.\d+)?%?"
)


@dataclass
class Citation:
    claimed: str
    sql: str
    actual: str | None = None
    ok: bool = False
    error: str | None = None


def _to_float(s: str) -> float | None:
    try:
        return float(str(s).replace(",", "").replace("$", "").replace("%", ""))
    except (ValueError, TypeError):
        return None


def _values_match(claimed: str, actual) -> bool:
    """True if `claimed` is `actual` rounded to the decimals it was written with."""
    c_num, a_num = _to_float(claimed), _to_float(actual)
    if c_num is None or a_num is None:
        return str(claimed).strip().lower() == str(actual).strip().lower()
    decimals = len(re.sub(r"[^\d.]", "", str(claimed)).partition(".")[2])
    return abs(c_num - a_num) <= 0.5 * 10**-decimals + 1e-9 * max(1.0, abs(a_num))


def extract_citations(text: str) -> list[Citation]:
    return [Citation(claimed=m.group(1), sql=m.group(2)) for m in CITATION_RE.finditer(text)]


def verify_citations(text: str) -> list[Citation]:
    """Re-execute every citation's query and compare against the claimed value."""
    citations = extract_citations(text)
    if not citations:
        return citations
    con = db.connect(read_only=True)
    try:
        for c in citations:
            if not is_safe_sql(c.sql):
                c.error = "unsafe or non-SELECT SQL"
                continue
            try:
                if not con.get_table_names(c.sql):
                    c.error = "the query reads no table"
                    continue
                row = con.execute(c.sql).fetchone()
            except Exception as e:  # noqa: BLE001 - report any DB error to the agent
                c.error = f"query failed: {e}"
                continue
            if row is None or row[0] is None:
                c.error = "query returned no rows"
                continue
            c.actual = str(row[0])
            c.ok = _values_match(c.claimed, row[0])
            if not c.ok:
                c.error = f"claimed {c.claimed!r} but query returns {c.actual!r}"
    finally:
        con.close()
    return citations


def uncited_numbers(text: str) -> list[str]:
    """Figures the draft states without a citation, in order."""
    prose = _NOT_A_CLAIM.sub(" ", CITATION_RE.sub(" ", text))
    return [m.group(0).strip(",") for m in _NUMBER.finditer(prose)]


def _nearest(day: int, month: int, to: date) -> date | None:
    """The date with this day and month closest to `to`; briefs omit the year."""
    options = []
    for year in (to.year - 1, to.year, to.year + 1):
        try:
            options.append(date(year, month, day))
        except ValueError:  # 31 June, or 29 February in a common year
            continue
    return min(options, key=lambda d: abs(d - to), default=None)


def wrong_weekdays(text: str, brief_date: date) -> list[str]:
    """Weekday names that don't match the date they are attached to."""
    problems = []
    for pattern in _WEEKDAY_WITH_DATE:
        for m in pattern.finditer(text):
            parts = m.groupdict()
            if parts.get("iso"):
                day = date.fromisoformat(parts["iso"])
            else:
                month = MONTHS.index(parts["month"].lower()) + 1
                day = _nearest(int(parts["day"]), month, brief_date)
            if day and not WEEKDAYS[day.weekday()].startswith(parts["weekday"]):
                problems.append(
                    f"wrong weekday in {m.group(0)!r}: {day} is a {WEEKDAYS[day.weekday()]}"
                )
    return problems


def review(text: str, brief_date: date) -> tuple[list[Citation], list[str]]:
    """Run every check. Returns the citations and what is wrong with the draft."""
    citations = verify_citations(text)
    problems = [f"{{{{{c.claimed}|{c.sql}}}}}: {c.error}" for c in citations if not c.ok]
    problems += [f"figure without a citation: {n}" for n in uncited_numbers(text)]
    problems += wrong_weekdays(text, brief_date)
    problems += [f"missing heading: {h}" for h in SECTIONS if h not in text]
    if not citations:
        problems.append("the draft cites no figures")
    if re.search(r"\{\{|\}\}", CITATION_RE.sub("", text)):
        problems.append("broken citation markup, or a draft that was cut off")
    return citations, problems


def render_brief(text: str) -> str:
    """The published text: citations become plain values, and $/MWh becomes AUD/MWh.

    GitHub sets whatever sits between two dollar signs as a formula, unless a
    digit follows the second one.
    """
    return re.sub(r"\$(?!\d)", "AUD", CITATION_RE.sub(lambda m: m.group(1), text))
