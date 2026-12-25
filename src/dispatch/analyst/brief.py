"""Generate, verify, and publish the daily NEM market brief.

Flow: the agent drafts a brief with cited figures -> verify.review checks it ->
problems go back to the agent, up to twice -> a draft that still has one is NOT
published. That day, or when the API is down, a data-only edition built from
fixed queries goes out instead, and the run exits non-zero so it gets noticed.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import anthropic

from dispatch import db
from dispatch.analyst import verify
from dispatch.analyst.llm import UsageTracker, log_run
from dispatch.analyst.tools import TOOL_SCHEMAS, execute_tool
from dispatch.config import (
    BRIEFS_DIR,
    EVIDENCE_DIR,
    MIN_INTERVALS,
    REGIONS,
    REPORTS_DIR,
    nem_today,
)

MAX_TOOL_TURNS = 25
MAX_REPAIRS = 2

SYSTEM_PROMPT = """\
You are Dispatch, a market analyst covering Australia's National Electricity
Market (NEM). You write a daily morning brief for energy professionals
(retailers, large energy users, battery operators).

Data rules - non-negotiable:
- EVERY figure in the brief must be written as a citation: {{value|SQL}} where
  SQL is a single read-only query whose FIRST returned cell equals the value.
  Example: average price was {{58.06|SELECT round(avg(rrp),2) FROM prices WHERE region='QLD1' AND nem_date = DATE '2026-05-01'}} AUD/MWh.
- That includes counts, percentages, temperatures, approximations and clock
  times, e.g. {{18:35|SELECT strftime(settlement_ts, '%H:%M') FROM prices WHERE region='SA1' AND nem_date = DATE '2026-05-01' ORDER BY rrp DESC LIMIT 1}}.
- Only these need no citation: dates, region codes, "5-minute", "24-hour", the
  288 intervals in a day, and the $300/MWh spike threshold.
- Write every other price as {{value|SQL}} AUD/MWh.
- Round values to at most 2 decimals, and round INSIDE the SQL (use round())
  so the query returns exactly what you claim.
- Keep SQL on one line, no braces in SQL. Use the run_sql tool to check every
  figure before citing it - never cite a number you have not queried.
- Model forecast probabilities come from get_spike_forecast; cite them with a
  SQL query against the forecasts table.
- Use only the weekday names given in the request; never work one out yourself.

Brief structure (markdown, keep these headings exactly):
# NEM Daily Brief - YYYY-MM-DD
## Yesterday at a glance  (2-4 sentences: prices, demand, notable regions)
## Notable events         (spikes, negative prices, unusual demand - or say it was quiet)
## Today's spike outlook  (the model's per-region spike probabilities + weather context)
## Bottom line            (1-2 sentences for a busy reader)

Style: precise, plain language, no hype. Explain *why* where the data
supports it (heat, low wind regions, etc.), and say so when it doesn't.
"""


@dataclass
class Draft:
    text: str
    citations: list[verify.Citation]
    problems: list[str]
    repairs: int = 0


def strip_preamble(text: str) -> str:
    """Drop any conversational lead-in before the brief's own heading.

    The agent is told to emit only the brief, but it sometimes narrates first
    ("Now I have everything needed for the brief.") or, after a repair round,
    explains the correction before restating the brief. That chatter reads as
    raw chatbot output in a published document, so cut everything above the
    first markdown H1. Text with no H1 is returned unchanged - better to
    publish an odd brief than to silently empty one.
    """
    for i, line in enumerate(text.splitlines(keepends=True)):
        if line.startswith("# "):
            return "".join(text.splitlines(keepends=True)[i:]).strip() + "\n"
    return text


def run_agent(user_prompt: str, tracker: UsageTracker, max_tokens: int = 16_000) -> str:
    """Manual tool-use loop; returns the final text.

    A reply that was cut off or refused returns nothing: half a brief is not a
    draft. Thinking counts towards max_tokens, so the limit leaves room for it.
    """
    messages = [{"role": "user", "content": user_prompt}]
    for _ in range(MAX_TOOL_TURNS):
        response = tracker.create(
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )
        if response.stop_reason != "tool_use":
            if response.stop_reason != "end_turn":
                print(f"Agent stopped early: {response.stop_reason}", file=sys.stderr)
                return ""
            return "".join(b.text for b in response.content if b.type == "text")
        messages.append({"role": "assistant", "content": response.content})
        results = [
            {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": execute_tool(block.name, block.input),
            }
            for block in response.content
            if block.type == "tool_use"
        ]
        messages.append({"role": "user", "content": results})
    raise RuntimeError("agent exceeded tool-turn limit")


def latest_complete_day() -> date:
    """Most recent day with full 5-minute coverage in every region.

    AEMO's current-month file trails the live market, so a naive 'yesterday'
    can be a day with a handful of intervals - technically verifiable figures
    that misrepresent the day. Report on complete days only.
    """
    con = db.connect(read_only=True)
    try:
        (day,) = con.execute(
            """
            SELECT max(date) FROM (
                SELECT date FROM daily WHERE n_intervals >= ?
                GROUP BY date HAVING count(*) = ?
            )
            """,
            [MIN_INTERVALS, len(REGIONS)],
        ).fetchone()
    finally:
        con.close()
    if day is None:
        raise SystemExit("No complete trading day in the warehouse - run `make ingest`.")
    return day


def opening_request(brief_date: date, report_day: date) -> str:
    return (
        f"Write the NEM daily brief for {brief_date:%A} {brief_date}. The last complete "
        f"trading day is {report_day:%A} {report_day}: 'Yesterday at a glance' and "
        f"'Notable events' cover that day only. The spike outlook is for "
        f"{brief_date:%A} {brief_date}. Use the tools to ground every figure, then "
        f"output ONLY the final markdown brief."
    )


def repair_request(request: str, draft: str, problems: list[str]) -> str:
    listed = "\n".join(f"- {p}" for p in problems)
    return (
        f"{request}\n\nYour previous draft was blocked by these checks:\n{listed}\n\n"
        "Re-check each one with run_sql and output the corrected full brief, starting at "
        "its '# NEM Daily Brief' heading, with no explanation of what you changed.\n\n"
        f"Previous draft:\n{draft}"
    )


def write_brief(brief_date: date, report_day: date, ask: Callable[[str], str]) -> Draft:
    """Ask for a draft and send it back with its problems until it passes."""
    request = opening_request(brief_date, report_day)
    text = strip_preamble(ask(request))
    draft = Draft(text, *verify.review(text, brief_date))
    while draft.problems and draft.repairs < MAX_REPAIRS:
        text = strip_preamble(ask(repair_request(request, draft.text, draft.problems)))
        draft = Draft(text, *verify.review(text, brief_date), repairs=draft.repairs + 1)
    return draft


def data_only_brief(brief_date: date, report_day: date) -> str:
    """The same four sections from fixed queries, cited like the agent's own."""
    con = db.connect(read_only=True)

    def cite(sql: str) -> str:
        return f"{{{{{con.execute(sql).fetchone()[0]}|{sql}}}}}"

    def daily(column: str, region: str) -> str:
        return cite(
            f"SELECT {column} FROM daily WHERE region='{region}' AND date=DATE '{report_day}'"
        )

    outlook = f"FROM forecasts WHERE target_date=DATE '{brief_date}'"
    prices = [
        f"| {r} | {daily('round(avg_rrp, 2)', r)} | {daily('round(max_rrp, 2)', r)} "
        f"| {daily('round(min_rrp, 2)', r)} | {daily('CAST(round(max_demand) AS INTEGER)', r)} |"
        for r in REGIONS
    ]
    events = [
        f"| {r} | {daily('spike_intervals', r)} | {daily('negative_intervals', r)} |"
        for r in REGIONS
    ]
    risk = [
        f"| {r} | {cite(f'SELECT round(100 * spike_probability, 1) {outlook} AND region={r!r}')}% |"
        for r in REGIONS
    ]
    top = cite(f"SELECT region {outlook} ORDER BY spike_probability DESC LIMIT 1")
    con.close()
    return "\n".join(
        [
            f"# NEM Daily Brief - {brief_date}",
            "",
            "*Data-only edition: no written analysis today.*",
            "",
            "## Yesterday at a glance",
            f"Prices (AUD/MWh) and peak demand (MW) for {report_day:%A} {report_day}.",
            "",
            "| Region | Average | Highest | Lowest | Peak demand |",
            "|---|---|---|---|---|",
            *prices,
            "",
            "## Notable events",
            "Intervals at or above the $300/MWh spike threshold, and below zero, out of 288.",
            "",
            "| Region | Spikes | Negative |",
            "|---|---|---|",
            *events,
            "",
            "## Today's spike outlook",
            "The model's probability that any 5-minute price reaches $300/MWh today.",
            "",
            "| Region | Risk |",
            "|---|---|",
            *risk,
            "",
            "## Bottom line",
            f"{top} carries the highest spike risk today.",
            "",
        ]
    )


def publish(draft: Draft, brief_date: date, report_day: date, footer: str) -> None:
    """Write the brief, and beside it every figure with the query that proves it."""
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    evidence = {
        "date": str(brief_date),
        "covers": str(report_day),
        "edition": "data-only" if draft.problems else "full",
        "figures": [
            {"claimed": c.claimed, "actual": c.actual, "sql": c.sql} for c in draft.citations
        ],
    }
    (EVIDENCE_DIR / f"{brief_date}.json").write_text(json.dumps(evidence, indent=1) + "\n")

    BRIEFS_DIR.mkdir(parents=True, exist_ok=True)
    text = (
        f"{verify.render_brief(draft.text)}\n\n---\n"
        f"*{len(draft.citations)} figures verified against source data "
        f"([queries](../evidence/{brief_date}.json)). {footer}*\n"
    )
    for name in (f"{brief_date}.md", "latest.md"):
        (BRIEFS_DIR / name).write_text(text)
    print(f"Published {brief_date} ({len(draft.citations)} figures verified). {footer}")


def main() -> None:
    brief_date, report_day, tracker = nem_today(), latest_complete_day(), UsageTracker()
    try:
        draft = write_brief(brief_date, report_day, lambda request: run_agent(request, tracker))
    except (anthropic.APIError, RuntimeError) as e:  # API down, out of credit, or stuck
        draft = Draft("", [], [f"{type(e).__name__}: {e}"])

    run = tracker.summary()
    log_run(
        REPORTS_DIR / "run_log.jsonl",
        run
        | {
            "date": str(brief_date),
            "n_citations": len(draft.citations),
            "n_failed": sum(not c.ok for c in draft.citations),
            "verified": not draft.problems,
            "edition": "data-only" if draft.problems else "full",
            "repairs": draft.repairs,
        },
    )
    if not draft.problems:
        footer = f"Generated for ${run['cost_usd']:.4f} in {run['latency_s']}s."
        publish(draft, brief_date, report_day, footer)
        return

    print("BLOCKED: no draft passed its checks.", file=sys.stderr)
    print("\n".join(f"- {p}" for p in draft.problems), file=sys.stderr)
    print(f"\nBlocked draft:\n{draft.text}", file=sys.stderr)
    text = data_only_brief(brief_date, report_day)
    citations, failures = verify.review(text, brief_date)
    if failures:
        raise SystemExit("The data-only edition failed too:\n" + "\n".join(failures))
    publish(Draft(text, citations, draft.problems), brief_date, report_day, "Data-only edition.")
    sys.exit(1)


if __name__ == "__main__":
    main()
