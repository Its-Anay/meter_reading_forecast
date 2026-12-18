"""Tests for the processed readings parquet and the cleaning SQL."""

import pandas as pd
import pytest

from meter_analysis.config import FREQ, MIN_COVERAGE, READINGS_PATH
from meter_analysis.data.prepare import build

COLUMNS = ["household_id", "ts", "kwh", "temperature", "is_holiday", "tariff", "acorn_group"]


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    if not READINGS_PATH.exists():
        pytest.skip("readings.parquet not built")
    return pd.read_parquet(READINGS_PATH)


def test_schema(df):
    assert list(df.columns) == COLUMNS
    assert pd.api.types.is_datetime64_any_dtype(df["ts"])
    assert df["kwh"].dtype == "float64" and df["temperature"].dtype == "float64"
    assert df["is_holiday"].dtype == bool
    assert set(df["tariff"].unique()) <= {"Std", "ToU"}
    assert df["acorn_group"].notna().all()


def test_sorted_and_unique(df):
    keys = df[["household_id", "ts"]]
    assert not keys.duplicated().any()
    assert keys.equals(keys.sort_values(["household_id", "ts"]).reset_index(drop=True))


def test_regular_spacing(df):
    steps = df.groupby("household_id")["ts"].diff().dropna()
    assert (steps == pd.Timedelta(FREQ)).all()


def test_kwh_non_negative(df):
    assert (df["kwh"].dropna() >= 0).all()


def test_coverage(df):
    cov = df.groupby("household_id")["kwh"].apply(lambda s: s.notna().mean())
    assert (cov >= MIN_COVERAGE).all()


def test_temperature_mostly_present(df):
    assert df["temperature"].notna().mean() > 0.99


def test_cleaning_sql_on_synthetic_csv(tmp_path):
    csv = tmp_path / "block_0.csv"
    csv.write_text(
        "LCLid,tstp,energy(kWh/hh)\n"
        "MAC1 ,2012-10-12 00:30:00.0000000, 0.5 \n"
        "MAC1 ,2012-10-12 00:30:00.0000000, 0.7 \n"  # duplicate key
        "MAC1 ,2012-10-12 01:00:00.0000000,Null\n"  # Null energy
        "MAC1 ,2012-10-12 01:30:00.0000000,-1\n"  # negative
        "MAC1 ,2012-10-12 02:00:00.0000000, 1.25 \n"
    )
    out = build(str(csv)).execute("SELECT * FROM clean ORDER BY ts").df()
    assert out["household_id"].tolist() == ["MAC1", "MAC1"]
    assert out["ts"].tolist() == [
        pd.Timestamp("2012-10-12 00:30"),
        pd.Timestamp("2012-10-12 02:00"),
    ]
    assert out["kwh"].tolist() == [0.7, 1.25]
