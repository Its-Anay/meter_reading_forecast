"""Tests for forecast baselines, metrics and a tiny XGBoost smoke test."""

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from meter_analysis.features import FEATURE_COLS, TARGET, build_features
from meter_analysis.forecast.baselines import evaluate, mae, naive_1d, naive_7d, rmse, wape


def test_metrics_known_values():
    y, yhat = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 5.0])
    assert mae(y, yhat) == pytest.approx(1.0)
    assert rmse(y, yhat) == pytest.approx(np.sqrt(5 / 3))
    assert wape(y, yhat) == pytest.approx(3 / 6)
    assert set(evaluate(y, yhat)) == {"mae", "rmse", "wape"}


def test_wape_with_zero_actuals():
    assert wape([0.0, 0.0, 2.0], [1.0, 0.0, 2.0]) == pytest.approx(0.5)


def test_baselines_pick_lag_columns():
    df = pd.DataFrame({"lag_48": [1.0, 2.0], "lag_336": [3.0, 4.0]})
    assert naive_1d(df).tolist() == [1.0, 2.0]
    assert naive_7d(df).tolist() == [3.0, 4.0]


def test_xgboost_smoke():
    rng = np.random.default_rng(0)
    ts = pd.date_range("2013-01-01", periods=21 * 48, freq="30min")
    slot = ts.hour * 2 + ts.minute // 30
    df = pd.DataFrame(
        {
            "household_id": "A",
            "ts": ts,
            "kwh": np.sin(slot / 48 * 2 * np.pi) + 1 + rng.normal(0, 0.1, len(ts)),
            "temperature": 10.0,
            "is_holiday": False,
            "tariff": "Std",
            "acorn_group": "Affluent",
        }
    )
    feats = build_features(df).dropna(subset=FEATURE_COLS + [TARGET])
    model = xgb.XGBRegressor(
        n_estimators=5, tree_method="hist", enable_categorical=True, max_depth=3
    )
    model.fit(feats[FEATURE_COLS], feats[TARGET])
    pred = model.predict(feats[FEATURE_COLS])
    assert pred.shape == (len(feats),)
    assert np.isfinite(pred).all()
