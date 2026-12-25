"""How a draft becomes a brief: repaired if it can be, replaced if it can't.

The model is scripted, so this runs without an API key.
"""
import json
from datetime import date
from types import SimpleNamespace

import anthropic
import pytest
from test_scorecard import forecast_for
from test_verify import BRIEF_DAY, GOOD_BRIEF

from dispatch import db
from dispatch.analyst import brief, verify
from dispatch.analyst.brief import (
    data_only_brief,
    latest_complete_day,
    run_agent,
    write_brief,
)
from dispatch.analyst.llm import UsageTracker
from dispatch.models.train import publish_forecasts

REPORT_DAY = date(2026, 2, 14)


def scripted(*drafts):
    """Returns each draft in turn, and keeps the requests it was sent."""
    queue, requests = list(drafts), []

    def ask(request: str) -> str:
        requests.append(request)
        return queue.pop(0)

    return ask, requests


def test_a_clean_draft_is_accepted_first_time(warehouse):
    ask, requests = scripted(GOOD_BRIEF)
    draft = write_brief(BRIEF_DAY, REPORT_DAY, ask)
    assert (draft.text, draft.problems, draft.repairs) == (GOOD_BRIEF, [], 0)
    assert len(requests) == 1


def test_the_request_gives_the_weekdays(warehouse):
    """Left to work them out, the model got most published weekdays wrong."""
    ask, requests = scripted(GOOD_BRIEF)
    write_brief(BRIEF_DAY, REPORT_DAY, ask)
    assert "Sunday 2026-02-15" in requests[0]
    assert "Saturday 2026-02-14" in requests[0]


def test_problems_go_back_to_the_model(warehouse):
    ask, requests = scripted(GOOD_BRIEF.replace("{{5|", "{{6|"), GOOD_BRIEF)
    draft = write_brief(BRIEF_DAY, REPORT_DAY, ask)
    assert "claimed '6'" in requests[1]
    assert (draft.text, draft.problems, draft.repairs) == (GOOD_BRIEF, [], 1)


def test_an_empty_draft_gets_a_second_chance(warehouse):
    ask, _ = scripted("", GOOD_BRIEF)
    assert write_brief(BRIEF_DAY, REPORT_DAY, ask).problems == []


def test_a_draft_that_never_passes_stays_blocked(warehouse):
    ask, requests = scripted("", "", "")
    assert write_brief(BRIEF_DAY, REPORT_DAY, ask).problems
    assert len(requests) == 3


@pytest.mark.parametrize("reason", ["max_tokens", "refusal"])
def test_a_cut_off_or_refused_reply_is_not_a_draft(reason):
    text = SimpleNamespace(type="text", text=GOOD_BRIEF)
    reply = SimpleNamespace(stop_reason=reason, content=[text])
    assert run_agent("write", SimpleNamespace(create=lambda **_: reply)) == ""


def test_the_day_reported_is_complete_in_every_region(warehouse):
    con = db.connect()
    con.execute(
        "UPDATE daily SET n_intervals = 12 WHERE region = 'TAS1' AND date = ?", [REPORT_DAY]
    )
    con.close()
    assert latest_complete_day() == date(2026, 2, 13)


@pytest.fixture
def site(warehouse, tmp_path, monkeypatch):
    """Everything main() needs, with a forecast in place and output in a temp folder."""
    reports = tmp_path / "reports"
    monkeypatch.setattr(brief, "REPORTS_DIR", reports)
    monkeypatch.setattr(brief, "BRIEFS_DIR", reports / "briefs")
    monkeypatch.setattr(brief, "EVIDENCE_DIR", reports / "evidence")
    monkeypatch.setattr(brief, "nem_today", lambda: BRIEF_DAY)
    publish_forecasts(forecast_for(BRIEF_DAY, 0.123))
    return reports


def test_the_data_only_edition_passes_the_same_checks(site):
    text = data_only_brief(BRIEF_DAY, REPORT_DAY)
    citations, problems = verify.review(text, BRIEF_DAY)
    assert problems == []
    assert len(citations) > 20
    assert "| SA1 | 12.3% |" in verify.render_brief(text)


def test_a_good_draft_is_published_with_its_evidence(site, monkeypatch):
    monkeypatch.setattr(brief, "run_agent", lambda *_: GOOD_BRIEF)
    brief.main()
    published = (site / "briefs" / "2026-02-15.md").read_text()
    assert "{{" not in published
    assert (site / "briefs" / "latest.md").read_text() == published
    evidence = json.loads((site / "evidence" / "2026-02-15.json").read_text())
    assert (evidence["covers"], evidence["edition"]) == ("2026-02-14", "full")
    assert evidence["figures"][-1] == {
        "claimed": "5",
        "actual": "5",
        "sql": "SELECT count(DISTINCT region) FROM prices",
    }


def out_of_credit(*_):
    """What eleven days in November 2026 looked like."""
    response = SimpleNamespace(request=None, status_code=400, headers={})
    raise anthropic.BadRequestError("Your credit balance is too low", response=response, body=None)


@pytest.mark.parametrize("agent", [out_of_credit, lambda *_: ""])
def test_without_a_usable_draft_the_data_still_goes_out(site, monkeypatch, agent):
    """The record keeps no gaps, and the failing exit code flags the run."""
    monkeypatch.setattr(brief, "run_agent", agent)
    with pytest.raises(SystemExit) as stop:
        brief.main()
    assert stop.value.code == 1
    assert "Data-only edition" in (site / "briefs" / "2026-02-15.md").read_text()
    (run,) = [json.loads(line) for line in (site / "run_log.jsonl").read_text().splitlines()]
    assert (run["edition"], run["verified"]) == ("data-only", False)


def test_cost_uses_the_published_prices():
    """Sonnet 5 per million tokens: $2 in, $10 out, $2.50 to cache, $0.20 from cache."""
    million = 1_000_000
    assert UsageTracker("claude-sonnet-5", input_tokens=million).cost_usd == 2.0
    assert UsageTracker("claude-sonnet-5", output_tokens=million).cost_usd == 10.0
    assert UsageTracker("claude-sonnet-5", cache_write_tokens=million).cost_usd == 2.5
    assert UsageTracker("claude-sonnet-5", cache_read_tokens=million).cost_usd == 0.2


def test_calls_are_cached_and_every_token_is_counted():
    """The agent resends the whole conversation each turn, so caching it pays."""
    sent = {}
    usage = SimpleNamespace(
        input_tokens=1, output_tokens=2, cache_creation_input_tokens=3, cache_read_input_tokens=4
    )

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(usage=usage)

    tracker = UsageTracker("claude-sonnet-5")
    tracker._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    tracker.create(max_tokens=10)
    assert sent["cache_control"] == {"type": "ephemeral"}
    assert (
        tracker.input_tokens,
        tracker.output_tokens,
        tracker.cache_write_tokens,
        tracker.cache_read_tokens,
    ) == (1, 2, 3, 4)
