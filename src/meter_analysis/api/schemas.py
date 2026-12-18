"""Pydantic request/response models for the prediction API."""

import datetime as dt
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Reading = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ModelInfo(BaseModel):
    name: str
    version: str
    alias: str


class Health(BaseModel):
    status: str = Field(examples=["ok"])
    models: list[ModelInfo]


class Household(BaseModel):
    household_id: str = Field(examples=["MAC000002"])
    tariff: str = Field(description="Std or ToU (dynamic time-of-use)", examples=["Std"])
    acorn_group: str = Field(examples=["Affluent"])
    first_ts: dt.datetime = Field(description="First reading in the meter data store")
    last_ts: dt.datetime = Field(description="Last reading in the meter data store")


class ForecastPoint(BaseModel):
    ts: dt.datetime = Field(description="Start of the half-hour")
    forecast_kwh: float = Field(description="XGBoost day-ahead forecast (clipped at 0)")
    baseline_kwh: float | None = Field(description="naive_7d: same slot one week earlier")
    actual_kwh: float | None = Field(description="Measured value, null if unavailable")


class ForecastResponse(BaseModel):
    household_id: str
    date: dt.date
    model_version: str
    points: list[ForecastPoint] = Field(description="48 half-hourly points")
    total_forecast_kwh: float
    mae_forecast: float | None = Field(description="Only when all 48 actuals exist")
    mae_baseline: float | None = Field(description="Only when all 48 actuals exist")


class AnomalyRequest(BaseModel):
    """One household-day: exactly 48 half-hourly readings in kWh, starting at 00:00."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "household_id": "MAC000002",
                "readings": [0.15] * 12 + [0.3] * 12 + [0.5] * 12 + [0.9] * 12,
            }
        }
    )

    household_id: str = Field(min_length=1)
    readings: list[Reading] = Field(min_length=48, max_length=48)


class AnomalyResponse(BaseModel):
    anomaly_score: float = Field(description="Higher = more anomalous")
    is_anomaly: bool = Field(description="anomaly_score >= threshold")
    threshold: float
    known_household: bool = Field(
        description="False if the household was not seen in training (global baseline used)"
    )
