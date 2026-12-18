# Meter Analysis — Build Plan

AMI-style analytics on the **Smart Meters in London** dataset: day-ahead load forecasting
(XGBoost vs baselines), anomaly / meter-fault detection (Isolation Forest), MLflow tracking,
and a FastAPI prediction service.

**Scope: core only.** No Docker, CI, dashboards, GenAI, or monitoring extras.

---

## 1. Decisions (fixed)

| Topic | Decision |
|---|---|
| Data | Kaggle `jeanmidev/smart-meters-in-london`, half-hourly blocks `5, 25, 50, 65, 85, 100` (300 households, 100 per ACORN group, ~410 MB raw) + `weather_hourly_darksky.csv`, `uk_bank_holidays.csv`, `informations_households.csv` |
| SQL | Cleaning + aggregation written as **DuckDB SQL** files in `sql/` (covers the JD's SQL requirement) |
| Forecast task | **Day-ahead**: at midnight, predict the 48 half-hours of the next day |
| Leakage rule | Every lag/rolling feature uses data shifted **≥ 48 steps**. Weather uses actuals as a stand-in for a weather forecast (documented assumption) |
| Model | One **global** XGBoost model across all households |
| Baselines | `naive_1d` (same slot yesterday = lag 48), `naive_7d` (same slot last week = lag 336) |
| Split (time-based) | train `< 2013-07-01` · val `2013-07-01 … 2013-09-30` (early stopping) · test `2013-10-01 … 2014-02-27` |
| Metrics | MAE, RMSE, WAPE (no MAPE — zeros) + MAE by hour-of-day |
| Anomaly unit | One **household-day** (48 readings) → daily profile features → Isolation Forest |
| Anomaly eval | Inject synthetic anomalies into test days: `spike`, `theft_drop`, `flatline` (stuck meter), `zero_gap` (comms failure). Report precision / recall per type + ROC-AUC |
| Tracking | MLflow, `sqlite:///mlflow.db`, artifacts in `mlartifacts/`. Registered models `load_forecaster` and `anomaly_detector`, alias `champion` |
| API | FastAPI, loads models from the registry by alias, reads meter history from the processed Parquet (acts as the "meter data store") |
| Tooling | Python 3.12, uv, pandas, duckdb, xgboost, scikit-learn, mlflow, fastapi, pytest, ruff |

---

## 2. Repo layout

```
meter_analysis/
├── PLAN.md
├── README.md                      # results + how to run (written last)
├── pyproject.toml
├── sql/
│   ├── clean_readings.sql         # raw CSV → typed, deduped, valid readings
│   ├── weather_halfhourly.sql     # hourly weather → 30-min grid
│   └── daily_profiles.sql         # household-day aggregates (used by anomaly)
├── src/meter_analysis/
│   ├── config.py                  # paths, constants, dates (written by orchestrator)
│   ├── data/
│   │   ├── download.py            # selective Kaggle download → data/raw/
│   │   └── prepare.py             # runs sql/ via DuckDB → data/processed/readings.parquet
│   ├── features.py                # lags, rolling stats, calendar, weather
│   ├── forecast/
│   │   ├── baselines.py
│   │   └── train.py               # baselines + XGBoost, MLflow logging, registry
│   ├── anomaly/
│   │   ├── profiles.py            # household-day feature vectors
│   │   ├── inject.py              # synthetic anomaly injection
│   │   └── train.py               # Isolation Forest, eval, MLflow, registry
│   └── api/
│       ├── schemas.py             # pydantic request/response models
│       └── main.py                # FastAPI app
├── tests/
├── notebooks/01_eda.ipynb         # quick EDA + plots for README
└── data/  mlflow.db  mlartifacts/ # git-ignored
```

---

## 3. Data contracts

**`data/processed/readings.parquet`** — one row per household × half-hour, regular 30-min grid
| column | type | notes |
|---|---|---|
| `household_id` | str | e.g. `MAC000002` |
| `ts` | timestamp (naive, UK local as given) | start of the half-hour |
| `kwh` | float64 | NaN where missing (gaps kept, not filled) |
| `temperature` | float64 | from hourly weather, forward-filled to 30 min |
| `is_holiday` | bool | UK bank holiday |
| `tariff` | str | `Std` / `ToU` |
| `acorn_group` | str | ACORN-x |

Households with < 80 % non-missing readings over their active span are dropped.

**Features** (`features.build_features(df) -> DataFrame`) — adds to the above:
- lags: `lag_48`, `lag_96`, `lag_144`, `lag_336`
- rolling over series shifted by 48: `roll_mean_48`, `roll_std_48`, `roll_mean_336`, `roll_max_48`
- calendar: `slot` (0–47), `dow`, `month`, `is_weekend`, `is_holiday`
- weather: `temperature`
- household: `hh_mean_kwh` (computed on **train period only**), `tariff`, `acorn_group` as categoricals
- target: `kwh`

**Daily profiles** (one row per household-day with all 48 readings): `total`, `peak`, `peak_slot`,
`night_base` (mean 00:00–05:00), `std`, `zero_frac`, `max_flat_run` (longest run of identical
values), `day_night_ratio`.

---

## 4. Execution phases (Sonnet executors, orchestrated by Opus)

Each phase ends with an orchestrator review (code read + tests run) before the next starts.

| Phase | Who | Task | Done when |
|---|---|---|---|
| 0 | Opus | `config.py`, folders, PLAN approved, first commit | — |
| 1 | Agent A | `download.py`, `prepare.py`, `sql/clean_readings.sql`, `sql/weather_halfhourly.sql`, tests | `readings.parquet` exists and matches contract; tests pass |
| 2 | Agent B | `features.py` + **leakage test** (changing any value at/after midnight of day D must not change features for day D) | tests pass |
| 3a | Agent C ∥ | forecasting: baselines, XGBoost, metrics, plots, MLflow, register `load_forecaster@champion` | XGBoost beats both baselines on test WAPE; run visible in MLflow |
| 3b | Agent D ∥ | anomaly: `daily_profiles.sql`, profiles, injection, Isolation Forest, eval, MLflow, register `anomaly_detector@champion` | per-type precision/recall logged |
| 4 | Agent E | FastAPI: `GET /health`, `GET /households`, `GET /forecast/{household_id}?date=YYYY-MM-DD` (48 preds + baseline + actuals if known), `POST /anomaly/score` (household_id + 48 readings → score, flag); tests with TestClient | `uvicorn` serves; tests pass |
| 5 | Opus | EDA notebook plots, README with results table + learnings, final review, commit | — |

Phases 3a and 3b run in parallel.

---

## 5. What you'll learn (orchestrator explains after each phase)

1. **Phase 1** — DuckDB: SQL directly on CSV/Parquet; regularising a time series onto a grid.
2. **Phase 2** — Leakage in time-series features, and why "≥ horizon" lags matter.
3. **Phase 3a** — Global vs per-series models; why baselines are mandatory; WAPE vs MAPE.
4. **Phase 3b** — Unsupervised anomaly detection and how to evaluate without labels.
5. **Phase 3/4** — MLflow runs, registry, aliases; serving a registered model behind an API.

---

## 6. Commands (target)

```bash
uv run python -m meter_analysis.data.download
uv run python -m meter_analysis.data.prepare
uv run python -m meter_analysis.forecast.train
uv run python -m meter_analysis.anomaly.train
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
uv run uvicorn meter_analysis.api.main:app --reload
uv run pytest
```
