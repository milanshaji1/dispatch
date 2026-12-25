"""Train the production spike model on all history and forecast the brief's day.

The brief goes out each morning with an outlook for that same day, so the
target is today in NEM time, forecast from data up to the end of yesterday.

Writes:
- models_artifacts/spike_model.txt      (LightGBM booster)
- reports/forecasts.csv                 (tracked log, one row per region per day)
- `forecasts` table in DuckDB           (that log, for the analyst to query)
"""
from __future__ import annotations

from datetime import date, timedelta

import lightgbm as lgb
import pandas as pd

from dispatch import db
from dispatch.config import MODELS_DIR, nem_now, nem_today
from dispatch.models.backtest import LGB_PARAMS
from dispatch.models.features import build_features, feature_columns, load_daily
from dispatch.models.scorecard import record_forecast


def train_full(save: bool = True) -> tuple[lgb.LGBMClassifier, list[str]]:
    feats = build_features()
    cols = feature_columns(feats)
    model = lgb.LGBMClassifier(**LGB_PARAMS)
    model.fit(feats[cols], feats["spike"])
    if save:
        MODELS_DIR.mkdir(exist_ok=True)
        model.booster_.save_model(str(MODELS_DIR / "spike_model.txt"))
    return model, cols


def predict(model: lgb.LGBMClassifier, cols: list[str], target: date) -> pd.DataFrame:
    """Spike probability per region for `target`, one row each."""
    history = load_daily(target)
    feats = build_features(history)
    day = pd.Timestamp(target)
    rows = feats[feats["date"] == day].copy()
    rows["spike_probability"] = model.predict_proba(rows[cols])[:, 1]
    out = rows[["region", "date", "spike_probability", "tmax"]].rename(
        columns={"date": "target_date", "tmax": "tmax_forecast"}
    )
    out["data_through"] = history.loc[history["date"] < day, "date"].max()
    out["generated_at"] = pd.Timestamp(nem_now()).floor("s")
    return out.reset_index(drop=True)


def publish_forecasts(log: pd.DataFrame) -> None:
    """Load the forecast log into the warehouse, so the brief cites what was logged."""
    con = db.connect()
    con.register("log_df", log)
    con.execute(
        """
        CREATE OR REPLACE TABLE forecasts AS
        SELECT region, CAST(target_date AS DATE) AS target_date, spike_probability,
               tmax_forecast, CAST(data_through AS DATE) AS data_through, generated_at
        FROM log_df
        """
    )
    con.close()


def main() -> None:
    target = nem_today()
    model, cols = train_full()
    forecast = predict(model, cols, target)
    data_through = forecast["data_through"].iloc[0].date()
    if data_through < target - timedelta(days=1):
        print(f"WARNING: forecasting {target} from data that ends {data_through}")
    publish_forecasts(record_forecast(forecast))
    print(forecast.to_string(index=False))


if __name__ == "__main__":
    main()
