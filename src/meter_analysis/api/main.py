"""FastAPI prediction service: day-ahead load forecast and daily anomaly scoring.

Models come from the MLflow registry (alias `champion`); meter history is read on demand from
the processed Parquet file with DuckDB, which acts as the meter data store.
"""

import datetime as dt
from contextlib import asynccontextmanager

import duckdb
import mlflow
import mlflow.pyfunc
import mlflow.xgboost
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mlflow import MlflowClient

from meter_analysis.anomaly.model import READING_COLS
from meter_analysis.api.schemas import (
    AnomalyRequest,
    AnomalyResponse,
    ForecastPoint,
    ForecastResponse,
    Health,
    Household,
    ModelInfo,
)
from meter_analysis.config import (
    ANOMALY_MODEL_NAME,
    FORECAST_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_ALIAS,
    READINGS_PATH,
    SLOTS_PER_DAY,
    TRAIN_END,
)
from meter_analysis.features import FEATURE_COLS, make_forecast_frame

HISTORY_DAYS = 15  # days of history loaded before the forecast day (lag_336 needs 7)
MIN_HISTORY_DAYS = 8


def _query(sql: str, *params) -> pd.DataFrame:
    """Run SQL over the Parquet store on a fresh in-memory DuckDB connection."""
    con = duckdb.connect()
    try:
        return con.execute(sql, list(params)).df()
    finally:
        con.close()


def load_history(household_id: str, start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
    """Readings of one household with start <= ts < end."""
    return _query(
        f"SELECT * FROM read_parquet('{READINGS_PATH}') "
        "WHERE household_id = ? AND ts >= ? AND ts < ? ORDER BY ts",
        household_id,
        start,
        end,
    )


def load_household_means() -> pd.Series:
    """Mean kwh per household over the training period (same as features.household_means)."""
    df = _query(
        f"SELECT household_id, avg(kwh) AS m FROM read_parquet('{READINGS_PATH}') "
        "WHERE ts < CAST(? AS TIMESTAMP) GROUP BY household_id",
        TRAIN_END,
    )
    return df.set_index("household_id")["m"].rename("kwh")


def load_households() -> pd.DataFrame:
    """One row per household with static attributes and data range."""
    return _query(
        "SELECT household_id, any_value(tariff) AS tariff, any_value(acorn_group) AS acorn_group,"
        " min(ts) AS first_ts, max(ts) AS last_ts "
        f"FROM read_parquet('{READINGS_PATH}') GROUP BY household_id ORDER BY household_id"
    ).set_index("household_id", drop=False)


def _registry_model(client: MlflowClient, name: str) -> tuple[str, str]:
    """(model uri, version) of the champion alias for `name`."""
    version = client.get_model_version_by_alias(name, MODEL_ALIAS).version
    return f"models:/{name}@{MODEL_ALIAS}", str(version)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models, household metadata and train-period means once at startup."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    f_uri, f_ver = _registry_model(client, FORECAST_MODEL_NAME)
    a_uri, a_ver = _registry_model(client, ANOMALY_MODEL_NAME)
    app.state.forecaster = mlflow.xgboost.load_model(f_uri)
    app.state.detector = mlflow.pyfunc.load_model(a_uri)
    app.state.anomaly_python_model = app.state.detector.unwrap_python_model()
    app.state.versions = {FORECAST_MODEL_NAME: f_ver, ANOMALY_MODEL_NAME: a_ver}
    app.state.households = load_households()
    app.state.hh_means = load_household_means()
    yield


app = FastAPI(
    title="Smart Meter Analytics API",
    version="0.1.0",
    description=(
        "Day-ahead half-hourly load forecasts and daily anomaly scoring for smart meters "
        "(Smart Meters in London). Models are loaded from the MLflow registry "
        f"(alias `{MODEL_ALIAS}`); meter history is read from Parquet via DuckDB."
    ),
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """422 without echoing the input (which may hold non-JSON floats such as Infinity)."""
    errors = [{k: v for k, v in e.items() if k not in ("input", "ctx")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health", response_model=Health, summary="Service status and loaded model versions")
def health(request: Request) -> Health:
    versions = request.app.state.versions
    return Health(
        status="ok",
        models=[ModelInfo(name=n, version=v, alias=MODEL_ALIAS) for n, v in versions.items()],
    )


@app.get(
    "/households",
    response_model=list[Household],
    summary="List households in the meter data store",
    description="Static attributes and the available data range for each household.",
)
def households(request: Request) -> list[Household]:
    df = request.app.state.households
    return [Household(**r) for r in df.to_dict("records")]


@app.get(
    "/forecast/{household_id}",
    response_model=ForecastResponse,
    summary="Day-ahead forecast for one household-day",
    description=(
        "Forecasts the 48 half-hours of `date` using only readings before `date` 00:00 "
        "(plus calendar and weather). Returns the naive_7d baseline and, where measured, the "
        "actuals plus MAE of both. 404 for an unknown household; 422 if `date` is outside "
        f"the household's data or has fewer than {MIN_HISTORY_DAYS} days of history."
    ),
)
def forecast(request: Request, household_id: str, date: dt.date) -> ForecastResponse:
    state = request.app.state
    if household_id not in state.households.index:
        raise HTTPException(404, f"Unknown household: {household_id}")
    info = state.households.loc[household_id]
    first_day, last_day = info["first_ts"].date(), info["last_ts"].date()
    if date > last_day:
        raise HTTPException(422, f"date {date} is after the last reading ({last_day})")
    if date < first_day + dt.timedelta(days=MIN_HISTORY_DAYS):
        raise HTTPException(
            422,
            f"Need >= {MIN_HISTORY_DAYS} days of history; earliest forecastable date is "
            f"{first_day + dt.timedelta(days=MIN_HISTORY_DAYS)}",
        )

    day = pd.Timestamp(date)
    history = load_history(
        household_id, day - pd.Timedelta(days=HISTORY_DAYS), day + pd.Timedelta(days=1)
    )
    frame = make_forecast_frame(history, date, state.hh_means)
    pred = np.clip(state.forecaster.predict(frame[FEATURE_COLS]), 0, None)
    baseline = frame["lag_336"].to_numpy(dtype=float)

    actual = history.set_index("ts")["kwh"].reindex(frame["ts"]).to_numpy(dtype=float)
    complete = len(actual) == SLOTS_PER_DAY and not np.isnan(actual).any()
    nan_to_none = lambda v: None if np.isnan(v) else float(v)  # noqa: E731
    points = [
        ForecastPoint(
            ts=t.to_pydatetime(),
            forecast_kwh=float(p),
            baseline_kwh=nan_to_none(b),
            actual_kwh=nan_to_none(a),
        )
        for t, p, b, a in zip(frame["ts"], pred, baseline, actual, strict=True)
    ]
    return ForecastResponse(
        household_id=household_id,
        date=date,
        model_version=state.versions[FORECAST_MODEL_NAME],
        points=points,
        total_forecast_kwh=float(pred.sum()),
        mae_forecast=float(np.abs(actual - pred).mean()) if complete else None,
        mae_baseline=(
            float(np.abs(actual - baseline).mean())
            if complete and not np.isnan(baseline).any()
            else None
        ),
    )


@app.post(
    "/anomaly/score",
    response_model=AnomalyResponse,
    summary="Score one household-day for anomalies",
    description=(
        "Send 48 non-negative half-hourly kWh readings (00:00 first). The Isolation Forest "
        "compares the day with the household's own training-period baseline; households unseen "
        "in training use the global median baseline (`known_household: false`)."
    ),
)
def anomaly_score(request: Request, body: AnomalyRequest) -> AnomalyResponse:
    state = request.app.state
    row = pd.DataFrame([body.readings], columns=READING_COLS)
    row.insert(0, "household_id", body.household_id)
    out = state.detector.predict(row).iloc[0]
    model = state.anomaly_python_model
    return AnomalyResponse(
        anomaly_score=float(out["anomaly_score"]),
        is_anomaly=bool(out["is_anomaly"]),
        threshold=model.threshold,
        known_household=body.household_id in model.baselines.index,
    )
