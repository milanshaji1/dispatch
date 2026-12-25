"""The gate between the LLM and publication, including the seeded wrong numbers
that prove it blocks."""
from datetime import date

import pytest

from dispatch.analyst.verify import (
    _values_match,
    extract_citations,
    render_brief,
    review,
    uncited_numbers,
    verify_citations,
    wrong_weekdays,
)

BRIEF_DAY = date(2026, 2, 15)  # a Sunday, the day after the synthetic data ends

GOOD_BRIEF = """\
# NEM Daily Brief - 2026-02-15

## Yesterday at a glance
On Saturday 14 February, SA1 had {{288|SELECT n_intervals FROM daily WHERE region='SA1' AND date=DATE '2026-02-14'}} prices.

## Notable events
No 5-minute price reached the $300/MWh spike threshold.

## Today's spike outlook
SA1 carries the highest risk after {{45|SELECT count(*) FROM daily WHERE region='SA1'}} days of data.

## Bottom line
A quiet day in all {{5|SELECT count(DISTINCT region) FROM prices}} regions.
"""


def test_extracts_value_and_sql():
    text = "Price was {{58.06|SELECT round(avg(rrp),2) FROM prices}} today."
    (c,) = extract_citations(text)
    assert c.claimed == "58.06"
    assert c.sql == "SELECT round(avg(rrp),2) FROM prices"


def test_render_strips_sql_keeps_value():
    text = "Price was {{58.06|SELECT 1}} and demand {{6110|SELECT 2}} MW."
    assert render_brief(text) == "Price was 58.06 and demand 6110 MW."


def test_published_prices_are_not_read_as_formulas():
    """GitHub sets the text between two dollar signs as maths, unless a digit
    follows the second. "96.59 $/MWh and 65.28 $/MWh" garbled every early brief."""
    text = "NSW1 averaged {{96.59|SELECT 1}} $/MWh and QLD1 {{65.28|SELECT 2}} $/MWh, under $300/MWh."
    assert render_brief(text) == "NSW1 averaged 96.59 AUD/MWh and QLD1 65.28 AUD/MWh, under $300/MWh."


@pytest.mark.parametrize(
    ("claimed", "actual"),
    [
        ("58.06", 58.0612),
        ("58", 58.4),
        ("10,497", 10496.81),
        ("$1,234.50", 1234.5),
        ("-118.35", -118.35),
        ("12.5%", 12.5),
        ("QLD1", "qld1"),
        ("19:40", "19:40"),
    ],
)
def test_a_correctly_rounded_value_matches(claimed, actual):
    assert _values_match(claimed, actual)


@pytest.mark.parametrize(
    ("claimed", "actual"),
    [
        ("10,450", 10496.81),  # 47 MW out, but inside the old 0.5% tolerance
        ("58.06", 58.11),  # 5 cents out, but inside the old 0.051 tolerance
        ("0.05", 0.09),  # nearly double, also inside it
        ("58.06", 60.0),
        ("QLD1", "NSW1"),
    ],
)
def test_a_value_wrong_at_its_own_precision_does_not_match(claimed, actual):
    assert not _values_match(claimed, actual)


@pytest.mark.parametrize(
    "prose",
    [
        "Prices averaged {{58.06|SELECT 1}} $/MWh on Saturday 14 February 2026.",
        "No 5-minute price reached the $300/MWh threshold, or 300 $/MWh.",
        "SA1 fell below 0 AUD/MWh and stayed under 300 AUD/MWh.",
        "SA1 spent {{94|SELECT 2}} of 288 five-minute intervals below $0/MWh.",
        "The 24-hour outlook for NSW1 and TAS1 on 2026-02-15 is calm.",
        "Between February 10-14, and on the 9th, the 7-day average barely moved.",
        "Each price covers 5 minutes, and the outlook covers the next 24 hours.",
        "Two things stood out:\n1. SA1 was calm.\n2. So was TAS1.",
    ],
)
def test_dates_regions_and_fixed_terms_need_no_citation(prose):
    assert uncited_numbers(prose) == []


@pytest.mark.parametrize(
    ("prose", "found"),
    [
        ("Prices peaked at 446.01 $/MWh.", ["446.01"]),
        ("TAS1 carries a ~16.5% risk.", ["16.5%"]),
        ("SA1 bottomed out at -118.35 $/MWh at 14:15.", ["-118.35", "14:15"]),
        ("Demand reached 10,496 MW, up from {{9800|SELECT 1}}.", ["10,496"]),
        ("Averages stayed well under $100/MWh.", ["$100"]),
        ("A peak of $300.29 was the only spike.", ["$300.29"]),
        ("Prices were negative between roughly 8am and 3pm.", ["8am", "3pm"]),
        ("TAS1 averaged 7.0 $/MWh and peaked at 1,300 $/MWh.", ["7.0", "1,300"]),
        ("SA1 sat below zero for 12 hours.", ["12"]),
    ],
)
def test_figures_outside_a_citation_are_found(prose, found):
    assert uncited_numbers(prose) == found


@pytest.mark.parametrize(
    "prose",
    [
        "On Saturday, 14 February the market was calm.",
        "On Saturday 14th of February the market was calm.",
        "On Saturday, February 14 the market was calm.",
        "On February 14 (Saturday) the market was calm.",
        "On Saturday 2026-02-14 the market was calm.",
        "On 2026-02-14 (Sat) the market was calm.",
        "Saturday (2026-02-14) was calm.",
        "Risk is highest on Saturday.",
    ],
)
def test_right_weekdays_pass(prose):
    assert wrong_weekdays(prose, BRIEF_DAY) == []


@pytest.mark.parametrize(
    "prose",
    [
        "On Wednesday, 14 February the market was calm.",
        "On Wednesday, February 14 the market was calm.",
        "On 14 February (Wednesday) the market was calm.",
        "On Wednesday 2026-02-14 the market was calm.",
        "On 2026-02-14 (Wednesday) the market was calm.",
        "Wednesday (2026-02-14) was calm.",
        "Wednesday (14 February) was calm.",
    ],
)
def test_wrong_weekdays_are_reported(prose):
    (problem,) = wrong_weekdays(prose, BRIEF_DAY)
    assert "Saturday" in problem


def test_weekday_check_picks_the_nearest_year():
    """A New Year's Day brief talks about 31 December of the year before."""
    assert wrong_weekdays("Yesterday, Thursday 31 December", date(2027, 1, 1)) == []


class TestAgainstWarehouse:
    @pytest.fixture(autouse=True)
    def _warehouse(self, warehouse):
        pass

    def test_true_citation_verifies(self):
        text = "There are {{5|SELECT count(DISTINCT region) FROM prices}} regions."
        (c,) = verify_citations(text)
        assert c.ok, c.error

    def test_seeded_wrong_number_is_blocked(self):
        """The test this whole gate exists for: a fabricated figure must fail."""
        text = "There are {{99|SELECT count(DISTINCT region) FROM prices}} regions."
        (c,) = verify_citations(text)
        assert not c.ok
        assert "99" in c.error

    def test_unsafe_sql_is_rejected(self):
        text = "Total {{5|DROP TABLE prices}} regions."
        (c,) = verify_citations(text)
        assert not c.ok
        assert "unsafe" in c.error

    def test_a_query_that_reads_no_data_proves_nothing(self):
        (c,) = verify_citations("Prices hit {{9999|SELECT 9999}} yesterday.")
        assert not c.ok
        assert "reads no table" in c.error

    def test_a_good_brief_has_no_problems(self):
        citations, problems = review(GOOD_BRIEF, BRIEF_DAY)
        assert problems == []
        assert len(citations) == 3

    @pytest.mark.parametrize(
        ("old", "new", "complaint"),
        [
            ("{{5|", "{{6|", "claimed '6'"),
            ("A quiet day", "A quiet day under 80 $/MWh", "80"),
            ("Saturday 14 February", "Friday 14 February", "Saturday"),
            ("## Bottom line", "## Summary", "## Bottom line"),
        ],
    )
    def test_each_kind_of_mistake_blocks_the_brief(self, old, new, complaint):
        _, problems = review(GOOD_BRIEF.replace(old, new), BRIEF_DAY)
        assert len(problems) == 1
        assert complaint in problems[0]

    def test_a_draft_cut_off_inside_a_citation_is_blocked(self):
        """23 December 2026 was published ending in '{{16.9|SELECT round('."""
        _, problems = review(GOOD_BRIEF + "TAS1 reaches {{16.9|SELECT round(", BRIEF_DAY)
        assert any("cut off" in p for p in problems)

    def test_an_empty_draft_is_not_a_pass(self):
        """22 December 2026: the model returned no text and '0/0 citations failed'."""
        citations, problems = review("", BRIEF_DAY)
        assert citations == []
        assert problems
