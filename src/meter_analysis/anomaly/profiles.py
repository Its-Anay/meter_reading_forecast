"""Household-day profiles and the canonical, household-relative feature function.

`profile_features` is the single feature implementation used by training, evaluation and the API.
Features are relative to each household's own train-period baseline so that the Isolation Forest
flags unusual *days*, not big-consuming *households*.
"""

import duckdb
import numpy as np
import pandas as pd

from meter_analysis.config import READINGS_PATH, SLOTS_PER_DAY, SQL_DIR, TRAIN_END

NIGHT_SLOTS = 10  # 00:00-05:00
PROFILE_COLS = [f"p{i}" for i in range(SLOTS_PER_DAY)]
BASELINE_COLS = ["total_med", "peak_med", "night_med", *PROFILE_COLS]

# total_ratio, peak_ratio, night_ratio: day value / household median (train period)
# profile_corr: correlation with household mean profile (constant day -> 0)
# cv: std / mean of the day; zero_frac: share of exact zeros
# max_flat_run: longest run of identical consecutive readings (slots)
# max_jump_ratio: largest slot-to-slot change / household median peak
FEATURES = [
    "total_ratio",
    "peak_ratio",
    "night_ratio",
    "profile_corr",
    "cv",
    "zero_frac",
    "max_flat_run",
    "max_jump_ratio",
]


def load_daily_profiles(path=READINGS_PATH) -> pd.DataFrame:
    """Complete household-days via sql/daily_profiles.sql (household_id, day, readings, ...)."""
    sql = (SQL_DIR / "daily_profiles.sql").read_text().format(readings=path)
    df = duckdb.sql(sql).df()
    df["day"] = pd.to_datetime(df["day"])
    return df


def to_matrix(readings: pd.Series) -> np.ndarray:
    """Series of 48-element lists -> (n, 48) float array."""
    return np.asarray(readings.tolist(), dtype=float).reshape(-1, SLOTS_PER_DAY)


def household_baselines(days: pd.DataFrame, train_end: str = TRAIN_END) -> pd.DataFrame:
    """Per-household baselines from train-period days only.

    Index household_id; columns: median daily total, median peak, median night base and the mean
    48-slot profile (p0..p47).
    """
    days = days[days["day"] < pd.Timestamp(train_end)]
    x = to_matrix(days["readings"])
    stats = pd.DataFrame(
        {
            "household_id": days["household_id"].to_numpy(),
            "total_med": x.sum(1),
            "peak_med": x.max(1),
            "night_med": x[:, :NIGHT_SLOTS].mean(1),
        }
    )
    med = stats.groupby("household_id").median()
    prof = pd.DataFrame(x, columns=PROFILE_COLS)
    prof["household_id"] = days["household_id"].to_numpy()
    return med.join(prof.groupby("household_id").mean())[BASELINE_COLS]


def align_baselines(baselines: pd.DataFrame, household_ids) -> pd.DataFrame:
    """Baseline rows aligned to `household_ids`; unknown households get the global median row."""
    fallback = baselines.median()
    aligned = baselines.reindex(household_ids)
    return aligned.fillna(fallback).reset_index(drop=True)


def _max_run(equal: np.ndarray) -> np.ndarray:
    """Longest run of True along axis 1 of a boolean (n, m) array."""
    best = np.zeros(len(equal), dtype=int)
    cur = np.zeros(len(equal), dtype=int)
    for j in range(equal.shape[1]):
        cur = np.where(equal[:, j], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def max_flat_run(x: np.ndarray) -> np.ndarray:
    """Longest run of identical consecutive readings per day, in slots (>= 1)."""
    return _max_run(np.diff(x, axis=1) == 0) + 1


def zero_frac(x: np.ndarray) -> np.ndarray:
    """Fraction of exactly-zero readings per day."""
    return (x == 0).mean(axis=1)


def profile_corr(x: np.ndarray, mean_profile: np.ndarray) -> np.ndarray:
    """Pearson correlation of each day with the matching mean profile; degenerate -> 0."""
    xc = x - x.mean(1, keepdims=True)
    pc = mean_profile - mean_profile.mean(1, keepdims=True)
    denom = np.linalg.norm(xc, axis=1) * np.linalg.norm(pc, axis=1)
    num = (xc * pc).sum(1)
    return np.divide(num, denom, out=np.zeros(len(x)), where=denom > 1e-12)


def profile_features(readings: np.ndarray, baselines: pd.DataFrame) -> pd.DataFrame:
    """Household-relative feature matrix for (n, 48) days; `baselines` rows are aligned to days."""
    x = np.asarray(readings, dtype=float)
    b = baselines.reset_index(drop=True)
    total_med = b["total_med"].to_numpy()
    peak_med = b["peak_med"].to_numpy()
    mean_slot = total_med / SLOTS_PER_DAY
    eps = 1e-3
    night_den = np.maximum(b["night_med"].to_numpy(), 0.1 * mean_slot + eps)
    mean = x.mean(1)
    out = pd.DataFrame(
        {
            "total_ratio": x.sum(1) / (total_med + eps),
            "peak_ratio": x.max(1) / (peak_med + eps),
            "night_ratio": x[:, :NIGHT_SLOTS].mean(1) / night_den,
            "profile_corr": profile_corr(x, b[PROFILE_COLS].to_numpy()),
            "cv": np.divide(x.std(1), mean, out=np.zeros(len(x)), where=mean > 1e-9),
            "zero_frac": zero_frac(x),
            "max_flat_run": max_flat_run(x),
            "max_jump_ratio": np.abs(np.diff(x, axis=1)).max(1) / (peak_med + eps),
        }
    )
    return out[FEATURES]
