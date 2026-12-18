"""Naive baselines and forecast metrics."""

import numpy as np
import pandas as pd


def naive_1d(df: pd.DataFrame) -> pd.Series:
    """Same half-hour yesterday."""
    return df["lag_48"]


def naive_7d(df: pd.DataFrame) -> pd.Series:
    """Same half-hour last week."""
    return df["lag_336"]


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def wape(y, yhat) -> float:
    """Sum of absolute errors / sum of absolute actuals (robust to zeros)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / np.abs(y).sum())


def evaluate(y, yhat) -> dict[str, float]:
    return {"mae": mae(y, yhat), "rmse": rmse(y, yhat), "wape": wape(y, yhat)}
