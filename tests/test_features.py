"""Tests for feature engineering, using small synthetic data."""

import numpy as np
import pandas as pd
import pytest

from meter_analysis.config import TEST_END, TRAIN_END, VAL_END
from meter_analysis.features import (
    FEATURE_COLS,
    build_features,
    household_means,
    make_forecast_frame,
    split,
)


def make_df(start="2013-01-01", days=21, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days * 48, freq="30min")
    parts = []
    for hid, tariff, acorn in [("A", "Std", "Affluent"), ("B", "ToU", "Adversity")]:
        parts.append(
            pd.DataFrame(
                {
                    "household_id": hid,
                    "ts": ts,
                    "kwh": rng.random(len(ts)),
                    "temperature": rng.normal(10, 3, len(ts)),
                    "is_holiday": ts.normalize() == pd.Timestamp("2013-01-10"),
                    "tariff": tariff,
                    "acorn_group": acorn,
                }
            )
        )
    df = pd.concat(parts, ignore_index=True)
    df.loc[[5, 100, 600], "kwh"] = np.nan
    return df


def assert_same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        a[FEATURE_COLS].reset_index(drop=True), b[FEATURE_COLS].reset_index(drop=True)
    )


DAY = pd.Timestamp("2013-01-12")


@pytest.mark.parametrize("hid", ["A", "B"])
def test_no_leakage_from_day_d_onwards(hid):
    # hh_mean_kwh is train-period-only; synthetic data lies inside it, so pin it as in serving.
    df = make_df()
    means = household_means(df)
    base = build_features(df, means)
    changed = df.copy()
    mask = changed["ts"] >= DAY
    changed.loc[mask, "kwh"] = np.random.default_rng(1).random(mask.sum()) * 100
    new = build_features(changed, means)
    sel = lambda f: f[(f["household_id"] == hid) & (f["ts"].dt.normalize() == DAY)]  # noqa: E731
    assert len(sel(base)) == 48
    assert_same(sel(base), sel(new))


def test_no_cross_household_contamination():
    df = make_df()
    base = build_features(df)
    changed = df.copy()
    changed.loc[changed["household_id"] == "A", "kwh"] += 50
    new = build_features(changed)
    assert_same(base[base["household_id"] == "B"], new[new["household_id"] == "B"])


def test_first_rows_of_household_have_no_lags():
    f = build_features(make_df())
    b = f[f["household_id"] == "B"]
    assert b["lag_48"].iloc[:48].isna().all()
    assert b["lag_336"].iloc[:336].isna().all()
    assert b["roll_mean_48"].iloc[:48].isna().all()


def test_lags():
    df = make_df()
    f = build_features(df).set_index(["household_id", "ts"])
    kwh = f["kwh"]
    for hid in ["A", "B"]:
        for ts in [pd.Timestamp("2013-01-15 12:30"), pd.Timestamp("2013-01-18 00:00")]:
            row = f.loc[(hid, ts)]
            for lag, delta in [(48, "1D"), (96, "2D"), (144, "3D"), (336, "7D")]:
                expected = kwh.loc[(hid, ts - pd.Timedelta(delta))]
                got = row[f"lag_{lag}"]
                assert np.isclose(got, expected, equal_nan=True, atol=1e-6)


def test_hh_mean_uses_train_period_only():
    ts = pd.date_range(pd.Timestamp(TRAIN_END) - pd.Timedelta(days=2), periods=4 * 48, freq="30min")
    df = pd.DataFrame(
        {
            "household_id": "A",
            "ts": ts,
            "kwh": np.where(ts < pd.Timestamp(TRAIN_END), 1.0, 1000.0),
            "temperature": 0.0,
            "is_holiday": False,
            "tariff": "Std",
            "acorn_group": "Affluent",
        }
    )
    assert household_means(df)["A"] == 1.0
    assert (build_features(df)["hh_mean_kwh"] == 1.0).all()
    # household with no train rows -> NaN
    late = df[df["ts"] >= pd.Timestamp(TRAIN_END)].assign(household_id="C")
    assert build_features(late)["hh_mean_kwh"].isna().all()


def test_make_forecast_frame_matches_build_features():
    df = make_df()
    means = household_means(df)
    full = build_features(df, means)
    hist = df[df["household_id"] == "A"]
    expected = full[(full["household_id"] == "A") & (full["ts"].dt.normalize() == DAY)]
    got = make_forecast_frame(hist, DAY, means)  # history includes day D and later
    assert len(got) == 48
    assert_same(got, expected)

    # unaffected by kwh on/after the day, and works if those rows are absent
    changed = hist.copy()
    changed.loc[changed["ts"] >= DAY, "kwh"] = 999.0
    assert_same(make_forecast_frame(changed, str(DAY.date()), means), expected)
    assert_same(
        make_forecast_frame(hist[hist["ts"] < DAY], DAY, means),
        expected.assign(temperature=np.float32("nan"), is_holiday=np.float32(0)),
    )


def test_split_boundaries():
    ts = pd.to_datetime(
        ["2013-06-30 23:30", TRAIN_END, "2013-09-30 23:30", VAL_END, "2014-02-27 23:30", TEST_END],
        format="mixed",
    )
    df = pd.DataFrame({"ts": ts, "x": range(6)})
    train, val, test = split(df)
    assert list(train["x"]) == [0]
    assert list(val["x"]) == [1, 2]
    assert list(test["x"]) == [3, 4]
