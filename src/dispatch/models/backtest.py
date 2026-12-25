"""Rolling-origin backtest: the honest way to evaluate a time-series classifier.

Each fold trains on everything strictly before it and scores the days in it.
Refitting monthly is the usual backtest. Refitting daily replays the deployed
system, which retrains every morning. Aggregated metrics compare LightGBM
against two baselines any real analyst would demand:

- climatological: each region's historical spike frequency (constant score)
- persistence:    the region's spike frequency over the trailing 7 days

Metrics: PR-AUC (spikes are rare), ROC-AUC, Brier score, and recall at a 20%
alert budget - "if ops will only tolerate alerts on 1 day in 5, how many real
spike days do we catch?" The budget is spent over the whole window, so it
measures ranking; it is not a fixed alert threshold.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from dispatch.config import REPORTS_DIR
from dispatch.models.features import build_features, feature_columns

N_TEST_MONTHS = 6

LGB_PARAMS = {
    "objective": "binary",
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 40,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbose": -1,
    "random_state": 42,
}


def recall_at_budget(y_true: np.ndarray, score: np.ndarray, budget: float = 0.2) -> float:
    """Recall when alerting only on the top `budget` fraction of days.

    Days tied at the cut-off share the remaining alerts evenly. Persistence
    takes only eight values, so breaking its ties by row order would decide
    the baseline's score by accident.
    """
    if y_true.sum() == 0:
        return float("nan")
    k = max(1, int(len(score) * budget))
    cutoff = np.sort(score)[::-1][k - 1]
    above, tied = score > cutoff, score == cutoff
    caught = y_true[above].sum() + (k - above.sum()) * y_true[tied].mean()
    return float(caught / y_true.sum())


def gain_interval(
    preds: pd.DataFrame, baseline: str, metric: Callable, n_boot: int = 1000
) -> list[float]:
    """95% interval for how much the model beats a baseline by on `metric`.

    Resamples whole days rather than region-days, because regions spike together.
    """
    rng = np.random.default_rng(42)
    days = list(preds.reset_index(drop=True).groupby("date").indices.values())
    y, model, other = (preds[c].to_numpy() for c in ("y", "p_model", baseline))
    gains = []
    for _ in range(n_boot):
        rows = np.concatenate([days[i] for i in rng.integers(len(days), size=len(days))])
        gains.append(metric(y[rows], model[rows]) - metric(y[rows], other[rows]))
    return [float(q) for q in np.nanpercentile(gains, [2.5, 97.5])]


def metrics(y: np.ndarray, score: np.ndarray) -> dict:
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "brier": float(brier_score_loss(y, np.clip(score, 0, 1))),
        "recall_at_20pct": recall_at_budget(y, score, 0.2),
    }


def _score_fold(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    model = lgb.LGBMClassifier(**LGB_PARAMS, n_jobs=1).fit(train[cols], train["spike"])
    return pd.DataFrame(
        {
            "region": test["region"].to_numpy(),
            "date": test["date"].to_numpy(),
            "y": test["spike"].to_numpy(),
            "p_model": model.predict_proba(test[cols])[:, 1],
            # Baseline 1: per-region spike rate in the training data.
            "p_clim": test["region"].map(train.groupby("region")["spike"].mean()).to_numpy(),
            # Baseline 2: trailing 7-day spike frequency (already a feature).
            "p_persist": test["spike_roll7_mean"].fillna(0).to_numpy(),
        }
    )


def rolling_predictions(
    feats: pd.DataFrame, start: str, end: str, refit: str = "month"
) -> pd.DataFrame:
    """Out-of-sample predictions for every region-day from `start` to `end`."""
    feats = feats.sort_values("date").reset_index(drop=True)
    cols = feature_columns(feats)
    window = feats[feats["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    folds = window.groupby(window["date"].dt.to_period("M" if refit == "month" else "D"))
    jobs = []
    for _, test in folds:
        train = feats[feats["date"] < test["date"].min()]
        if train["spike"].sum() >= 10:
            jobs.append(delayed(_score_fold)(train, test, cols))
    return pd.concat(Parallel(n_jobs=-2)(jobs), ignore_index=True)


def summarise(preds: pd.DataFrame) -> dict:
    y = preds["y"].to_numpy()
    return {
        "n_test_days": len(preds),
        "n_spike_days": int(y.sum()),
        "test_window": f"{preds['date'].min().date()} .. {preds['date'].max().date()}",
        "spike_rate_test": float(y.mean()),
        "spike_days_by_region": preds.groupby("region")["y"].sum().astype(int).to_dict(),
        "lightgbm": metrics(y, preds["p_model"].to_numpy()),
        "climatological": metrics(y, preds["p_clim"].to_numpy()),
        "persistence_7d": metrics(y, preds["p_persist"].to_numpy()),
        "gain_95ci": {
            name: {
                "recall_at_20pct": gain_interval(preds, column, recall_at_budget),
                "pr_auc": gain_interval(preds, column, average_precision_score),
            }
            for name, column in {"climatological": "p_clim", "persistence_7d": "p_persist"}.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", help="first test day (default: last 6 months of data)")
    parser.add_argument("--end", help="last test day (default: last complete day)")
    parser.add_argument("--refit", choices=["month", "day"], default="month")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "backtest_results.json")
    args = parser.parse_args()

    feats = build_features()
    end = pd.Timestamp(args.end) if args.end else feats["date"].max()
    first_month = end.to_period("M") - (N_TEST_MONTHS - 1)
    start = pd.Timestamp(args.start) if args.start else first_month.start_time

    results = {"refit": args.refit} | summarise(
        rolling_predictions(feats, start, end, refit=args.refit)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
