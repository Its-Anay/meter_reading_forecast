"""Unit tests for anomaly features, injection and the daily-profiles SQL (no real data)."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from meter_analysis.anomaly import inject as inj
from meter_analysis.anomaly.profiles import (
    FEATURES,
    PROFILE_COLS,
    align_baselines,
    household_baselines,
    max_flat_run,
    profile_corr,
    profile_features,
    zero_frac,
)
from meter_analysis.config import SQL_DIR


def day(seed=0):
    return np.random.default_rng(seed).uniform(0.1, 1.0, 48)


def test_max_flat_run():
    x = np.array([[1, 2, 3, 4] * 12, [5.0] * 48, [1, 1, 1, 2, 2] + [3] * 43], dtype=float)
    assert max_flat_run(x).tolist() == [1, 48, 43]


def test_zero_frac():
    x = np.ones((2, 48))
    x[1, :12] = 0
    assert zero_frac(x).tolist() == [0.0, 0.25]


def test_profile_corr():
    prof = np.sin(np.linspace(0, 6, 48)) + 2
    x = np.vstack([prof * 3, -prof, np.full(48, 1.0)])
    corr = profile_corr(x, np.tile(prof, (3, 1)))
    assert corr == pytest.approx([1.0, -1.0, 0.0])


def test_profile_features_shape_and_baselines():
    days = pd.DataFrame(
        {
            "household_id": ["a"] * 3,
            "day": pd.to_datetime(["2013-01-01", "2013-01-02", "2013-01-03"]),
            "readings": [day(i).tolist() for i in range(3)],
        }
    )
    b = household_baselines(days)
    assert list(b.index) == ["a"] and set(PROFILE_COLS) <= set(b.columns)
    aligned = align_baselines(b, ["a", "unknown"])  # unknown -> global median
    assert aligned.shape[0] == 2 and not aligned.isna().any().any()
    f = profile_features(np.vstack([day(0), day(1)]), aligned)
    assert list(f.columns) == FEATURES and not f.isna().any().any()


@pytest.mark.parametrize("kind", inj.KINDS)
def test_injection_reproducible_and_copy(kind):
    x = day()
    orig = x.copy()
    a = inj.inject(x, kind, np.random.default_rng(1))
    b = inj.inject(x, kind, np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(x, orig)  # input untouched
    assert not np.array_equal(a, x)


def test_injection_semantics():
    x = day()
    rng = np.random.default_rng(3)
    spike = inj.inject(x, "spike", rng)
    assert 1 <= (spike != x).sum() <= 3 and (spike[spike != x] >= 5 * x[spike != x]).all()
    ratio = inj.inject(x, "theft_drop", rng) / x
    assert 0.15 <= ratio.min() and ratio.max() <= 0.4
    assert max_flat_run(inj.inject(x, "flatline", rng)[None])[0] >= 12
    z = inj.inject(x, "zero_gap", rng)
    assert max(len(r) for r in "".join("0" if v == 0 else "." for v in z).split(".")) >= 8


def test_inject_dataset_labels_and_seed():
    x = np.tile(day(), (500, 1))
    m1, l1 = inj.inject_dataset(x, seed=5, frac_per_kind=0.02)
    m2, l2 = inj.inject_dataset(x, seed=5, frac_per_kind=0.02)
    np.testing.assert_array_equal(m1, m2)
    assert (l1 == l2).all()
    assert {k: int((l1 == k).sum()) for k in inj.KINDS} == dict.fromkeys(inj.KINDS, 10)
    assert (m1[l1 == "normal"] == x[0]).all()


def test_daily_profiles_sql(tmp_path):
    ts = pd.date_range("2013-01-01", periods=96, freq="30min")  # two full days
    full = pd.DataFrame({"household_id": "h1", "ts": ts, "kwh": np.arange(96, dtype=float)})
    part = pd.DataFrame({"household_id": "h2", "ts": ts, "kwh": 1.0})
    part.loc[5, "kwh"] = np.nan  # day 1 incomplete; day 2 complete
    path = tmp_path / "r.parquet"
    # shuffled order -> list must still be ordered by ts
    pd.concat([full, part]).sample(frac=1, random_state=0).to_parquet(path)
    sql = (SQL_DIR / "daily_profiles.sql").read_text().format(readings=path)
    out = duckdb.sql(sql).df()
    assert out[["household_id", "day"]].astype(str).values.tolist() == [
        ["h1", "2013-01-01"],
        ["h1", "2013-01-02"],
        ["h2", "2013-01-02"],
    ]
    first = out.iloc[0]
    assert list(first["readings"]) == list(range(48))
    assert first["total"] == sum(range(48)) and first["peak"] == 47
    assert first["night_base"] == np.mean(range(10))
