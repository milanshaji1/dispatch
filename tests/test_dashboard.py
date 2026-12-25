"""The dashboard runs from the committed reports, so it can be hosted anywhere."""
import json
import shutil

import pytest
from streamlit.testing.v1 import AppTest
from test_scorecard import forecast_for

from dispatch import config, db
from dispatch.config import PROJECT_ROOT, REGIONS


@pytest.fixture
def reports(warehouse, tmp_path, monkeypatch):
    """What the daily run commits, and no warehouse beside it."""
    folder = tmp_path / "reports"
    dated_or_live = shutil.ignore_patterns("20??-*", "forecasts.csv", "scorecard.json")
    shutil.copytree(PROJECT_ROOT / "reports", folder, ignore=dated_or_live)
    db.export_recent(folder / "daily.csv")
    forecast_for("2026-02-15", 0.123).to_csv(folder / "forecasts.csv", index=False)
    monkeypatch.setattr(config, "REPORTS_DIR", folder)
    monkeypatch.setattr(config, "BRIEFS_DIR", folder / "briefs")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "nothing-here.duckdb")
    return folder


def run_app() -> AppTest:
    app = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert not app.warning
    return app


def test_forecast_brief_and_results_all_show(reports):
    app = run_app()
    tiles = {m.label: m.value for m in app.metric}
    assert {region: tiles[region] for region in REGIONS} == dict.fromkeys(REGIONS, "12%")
    assert any("15 February 2026" in c.value for c in app.caption)
    assert any("NEM Daily Brief" in m.value for m in app.markdown)
    assert len(app.dataframe) == 3


def test_brief_prices_are_not_read_as_formulas(reports):
    """Streamlit, like GitHub, sets text between two dollar signs as maths."""
    (reports / "briefs" / "latest.md").write_text("# NEM Daily Brief\nUp from $80 to $90.")
    (brief,) = [m.value for m in run_app().markdown if "NEM Daily Brief" in m.value]
    assert "\\$80 to \\$90" in brief


def test_the_export_holds_sixty_days(reports):
    rows = (reports / "daily.csv").read_text().splitlines()
    assert rows[0] == "region,date,avg_rrp,max_rrp"
    assert len(rows) - 1 == 45 * len(REGIONS)  # the synthetic warehouse has 45 days


def test_the_scorecard_shows_once_there_is_one(reports):
    metrics = {"recall_at_20pct": 0.5, "pr_auc": 0.4, "roc_auc": 0.7, "brier": 0.1}
    result = {"window": "2026-02-01 .. 2026-02-14", "n_region_days": 70, "n_spike_days": 9,
              "mean_forecast": 0.1, "model": metrics, "persistence_7d": metrics}
    (reports / "scorecard.json").write_text(json.dumps({"live": result}))
    assert len(run_app().dataframe) == 4
