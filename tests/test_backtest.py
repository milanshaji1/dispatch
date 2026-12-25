"""The evaluation itself needs testing: a wrong metric flatters every model."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from test_features import synthetic_daily

from dispatch.models.backtest import (
    gain_interval,
    recall_at_budget,
    rolling_predictions,
    summarise,
)
from dispatch.models.features import build_features


def test_recall_counts_spikes_inside_the_alert_budget():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    score = np.array([0.9, 0.8, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    # Two alerts allowed: the 0.9 (a spike) and the 0.8 (not one).
    assert recall_at_budget(y, score, 0.2) == 0.5


def test_recall_does_not_depend_on_row_order_when_scores_tie():
    """7-day persistence only takes eight values, so ties decide its score."""
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    score = np.full(10, 1 / 7)
    forward = recall_at_budget(y, score, 0.2)
    backward = recall_at_budget(y[::-1], score[::-1], 0.2)
    # Two alerts spread evenly over ten tied days catch a fifth of the spikes.
    assert forward == backward == pytest.approx(0.2)


@pytest.fixture(scope="module")
def daily():
    return synthetic_daily(days=150)


@pytest.mark.parametrize("refit", ["month", "day"])
def test_predictions_cover_only_the_window(daily, refit):
    feats = build_features(daily)
    preds = rolling_predictions(feats, "2025-05-01", "2025-05-06", refit=refit)
    assert preds["date"].min() == pd.Timestamp("2025-05-01")
    assert preds["date"].max() == pd.Timestamp("2025-05-06")
    assert len(preds) == 6 * daily["region"].nunique()


@pytest.mark.parametrize("refit", ["month", "day"])
def test_no_prediction_learns_from_its_own_future(daily, refit):
    """Rewriting everything after 3 May must leave the 1-3 May predictions alone."""
    tampered = daily.copy()
    tampered.loc[tampered["date"] > "2025-05-03", ["avg_rrp", "max_rrp"]] = 5000.0
    window = ("2025-05-01", "2025-05-03")
    before = rolling_predictions(build_features(daily), *window, refit=refit)
    after = rolling_predictions(build_features(tampered), *window, refit=refit)
    np.testing.assert_allclose(before["p_model"], after["p_model"])


def test_summary_reports_the_window_and_both_baselines(daily):
    preds = rolling_predictions(build_features(daily), "2025-04-01", "2025-05-30")
    out = summarise(preds)
    assert out["test_window"] == "2025-04-01 .. 2025-05-30"
    assert out["n_test_days"] == len(preds)
    assert {"lightgbm", "climatological", "persistence_7d"} <= set(out)


def scored_days(model_score) -> pd.DataFrame:
    """100 days in two regions with a spike every tenth day, and a constant baseline."""
    day = np.repeat(np.arange(100), 2)
    y = (day % 10 == 0).astype(int)
    dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(day, unit="D")
    return pd.DataFrame({"date": dates, "y": y, "p_model": model_score(y), "p_persist": 0.1})


@pytest.mark.parametrize("metric", [recall_at_budget, average_precision_score])
def test_a_clearly_better_model_has_an_interval_above_zero(metric):
    low, high = gain_interval(scored_days(lambda y: y * 0.9), "p_persist", metric)
    assert 0.5 < low <= high <= 1


@pytest.mark.parametrize("metric", [recall_at_budget, average_precision_score])
def test_a_model_no_better_than_the_baseline_has_an_interval_around_zero(metric):
    noise = np.random.default_rng(3).random(200)
    low, high = gain_interval(scored_days(lambda y: noise), "p_persist", metric)
    assert low < 0 < high
