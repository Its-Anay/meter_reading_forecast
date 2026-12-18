"""Day-ahead features: lags, rolling stats, calendar, weather, household info.

Leakage rule: at midnight before day D we forecast D, so no feature for a row in D may
use `kwh` with ts >= D 00:00. Every kwh-derived feature is shifted by >= HORIZON (48)
half-hours. Assumption: actual `temperature` stands in for a weather forecast.
Input must be on a regular 30-min grid per household (as produced by data.prepare).
"""

import time
from datetime import date

import numpy as np
import pandas as pd

from meter_analysis.config import (
    HORIZON,
    PROCESSED_DIR,
    READINGS_PATH,
    SEASON_WEEK,
    SLOTS_PER_DAY,
    TEST_END,
    TRAIN_END,
    VAL_END,
)

FEATURES_PATH = PROCESSED_DIR / "features.parquet"
TARGET = "kwh"
CATEGORICAL_COLS = ["tariff", "acorn_group"]
CATEGORIES = {
    "tariff": ["Std", "ToU"],
    "acorn_group": ["Affluent", "Comfortable", "Adversity"],
}
LAGS = [48, 96, 144, 336]
NUMERIC_COLS = (
    [f"lag_{k}" for k in LAGS]
    + ["roll_mean_48", "roll_std_48", "roll_max_48", "roll_mean_336"]
    + ["slot", "dow", "month", "is_weekend", "is_holiday", "temperature", "hh_mean_kwh"]
)
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def household_means(df: pd.DataFrame) -> pd.Series:
    """Mean kwh per household over the training period only (ts < TRAIN_END)."""
    train = df[df["ts"] < pd.Timestamp(TRAIN_END)]
    return train.groupby("household_id")["kwh"].mean()


def build_features(df: pd.DataFrame, hh_means: pd.Series | None = None) -> pd.DataFrame:
    """Return `df` (sorted by household, ts) with all FEATURE_COLS added."""
    out = df.sort_values(["household_id", "ts"]).reset_index(drop=True)
    g = out.groupby("household_id", sort=False)["kwh"]

    for k in LAGS:
        out[f"lag_{k}"] = g.shift(k)

    # Rolling windows over the series shifted by HORIZON, computed per household.
    def roll(window: int, min_periods: int, stat: str) -> pd.Series:
        return g.transform(
            lambda s: getattr(s.shift(HORIZON).rolling(window, min_periods=min_periods), stat)()
        )

    out["roll_mean_48"] = roll(SLOTS_PER_DAY, 24, "mean")
    out["roll_std_48"] = roll(SLOTS_PER_DAY, 24, "std")
    out["roll_max_48"] = roll(SLOTS_PER_DAY, 24, "max")
    out["roll_mean_336"] = roll(SEASON_WEEK, 168, "mean")

    ts = out["ts"]
    out["slot"] = ts.dt.hour * 2 + ts.dt.minute // 30
    out["dow"] = ts.dt.day_of_week
    out["month"] = ts.dt.month
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["is_holiday"] = out["is_holiday"].astype(int)

    if hh_means is None:
        hh_means = household_means(out)
    out["hh_mean_kwh"] = out["household_id"].map(hh_means)

    for col in NUMERIC_COLS:
        out[col] = out[col].astype(np.float32)
    for col, cats in CATEGORIES.items():
        out[col] = pd.Categorical(out[col], categories=cats)
    return out


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Time-based split: train < TRAIN_END, val [TRAIN_END, VAL_END), test [VAL_END, TEST_END)."""
    t0, t1, t2 = (pd.Timestamp(x) for x in (TRAIN_END, VAL_END, TEST_END))
    ts = df["ts"]
    return df[ts < t0], df[(ts >= t0) & (ts < t1)], df[(ts >= t1) & (ts < t2)]


def make_forecast_frame(
    history: pd.DataFrame, day: str | date, hh_means: pd.Series | None = None
) -> pd.DataFrame:
    """48 feature rows for `day` for one household, using only kwh before `day` 00:00."""
    start = pd.Timestamp(day).normalize()
    end = start + pd.Timedelta(days=1)
    hist = history[history["ts"] < end].copy()
    hist.loc[hist["ts"] >= start, "kwh"] = np.nan  # hide the forecast day's readings

    if hh_means is None:
        hh_means = household_means(history)
    hid = hist["household_id"].iloc[0]
    first = start if (hist["ts"] < start).sum() == 0 else hist["ts"].min()
    grid = pd.date_range(first, end - pd.Timedelta(minutes=30), freq="30min", name="ts")
    hist = hist.set_index("ts").reindex(grid).reset_index()  # adds missing day rows
    hist["household_id"] = hid
    for col in CATEGORICAL_COLS:
        hist[col] = history[col].dropna().iloc[0]
    hist["is_holiday"] = hist["is_holiday"].fillna(False).astype(bool)

    feats = build_features(hist, hh_means)
    return feats[feats["ts"] >= start].reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    feats = build_features(pd.read_parquet(READINGS_PATH))
    feats.to_parquet(FEATURES_PATH, index=False)
    print(f"rows: {len(feats):,}")
    print("NaN % per feature:")
    print((feats[FEATURE_COLS + [TARGET]].isna().mean() * 100).round(2).to_string())
    print(f"runtime: {time.time() - t0:.1f}s")
    print(f"file: {FEATURES_PATH} ({FEATURES_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
