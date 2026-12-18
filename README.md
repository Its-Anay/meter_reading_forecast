# Smart Meter Analytics: Load Forecasting & Anomaly Detection

End-to-end AMI (Advanced Metering Infrastructure) analytics on real half-hourly smart-meter data:
**SQL data pipeline → leakage-safe feature engineering → day-ahead load forecasting (XGBoost vs
baselines) → anomaly / meter-fault detection (Isolation Forest) → MLflow tracking & registry →
FastAPI prediction service.**

Data: [Smart Meters in London](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london)
(UK Power Networks Low Carbon London trial). 300 households sampled evenly across ACORN
socio-economic groups (100 Affluent / 100 Comfortable / 100 Adversity), Nov 2011 – Feb 2014,
8.8M half-hourly readings, joined with hourly weather and UK bank holidays.

## Results

### Day-ahead load forecasting
At midnight, forecast all 48 half-hours of the next day for each household. One global XGBoost
model across all households; evaluated on a held-out winter test period (Oct 2013 – Feb 2014,
1.98M half-hours) against naive baselines on identical rows.

| Model | MAE (kWh) | RMSE (kWh) | WAPE |
|---|---|---|---|
| naive_1d (same slot yesterday) | 0.134 | 0.278 | 0.578 |
| naive_7d (same slot last week) | 0.135 | 0.279 | 0.584 |
| **XGBoost** | **0.110** | **0.211** | **0.474** |

**18% lower WAPE and 24% lower RMSE than the best baseline.** Single-household half-hourly load is
dominated by unpredictable appliance events (kettle, shower, oven), so absolute error stays high at
this granularity. Errors peak in the evening (≈18:30). Details: [docs/forecast_results.md](docs/forecast_results.md).

![Forecast example](docs/figures/forecast_example.png)

### Anomaly & meter-fault detection
Each household-day (48 readings) becomes 8 features **relative to that household's own baseline**
(e.g. daily total vs its median, correlation with its typical profile, longest stuck-value run,
share of zero reads), so the model flags unusual *days* rather than large *households*. No labels
exist, so synthetic faults are injected into validation (threshold tuning) and test (evaluation).

| Injected anomaly | Utility meaning | Recall |
|---|---|---|
| `zero_gap`: ≥ 4 h of zeros | power / comms failure | **0.98** |
| `flatline`: value stuck from some slot | faulty meter | **0.90** |
| `spike`: 1–3 slots at 5–10× | metering error / abnormal load | 0.26 |
| `theft_drop`: whole day at 15–40% | revenue protection | 0.02 |

Test overall: ROC-AUC 0.90, precision 0.55, recall 0.54, false-positive rate 3.9% on normal days.

**Key finding:** faults with physical signatures (zeros, stuck values) are easy to catch
unsupervised. A single day of under-reporting is indistinguishable from a household being away,
so theft detection needs multi-day context (sustained drop vs recent level, peer comparison)
and ideally labels from field inspections. Details: [docs/anomaly_results.md](docs/anomaly_results.md).

![Anomaly scores](docs/figures/anomaly_score_by_kind.png)

### Exploratory analysis
Typical residential shape (overnight trough, evening peak at 18:00–20:00); daily consumption is
strongly temperature-driven (correlation −0.88). See [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

![Load profiles](docs/figures/eda_load_profiles.png)

## Architecture

```
Kaggle (selective download, ~410 MB)
   │  data/download.py
   ▼
DuckDB SQL (sql/clean_readings.sql, weather_halfhourly.sql)      ← cleaning, dedup, 30-min grid,
   │  data/prepare.py                                               weather/holiday/household joins
   ▼
readings.parquet ──► features.py (lags ≥ 48, rolling, calendar, weather)
   │                    │
   │                    ▼
   │              forecast/train.py ── baselines + XGBoost ──┐
   │                                                         ├──► MLflow (runs, metrics, plots,
   └─► sql/daily_profiles.sql ─► anomaly/train.py ───────────┘     model registry @champion)
                                 (Isolation Forest, injection eval)          │
                                                                             ▼
                                           api/main.py (FastAPI) ◄── loads models by alias,
                                                                      queries Parquet via DuckDB
```

**Design decisions**
- **Leakage-safe by construction.** Every consumption-derived feature is shifted by ≥ 48 slots, so
  it is known at forecast time (midnight). A unit test overwrites all readings from day D onward
  with random values and asserts day D's features are unchanged.
- **Train/serve consistency.** The API builds features with the same `make_forecast_frame` used
  offline; a test asserts the API forecast equals the model's prediction on the training feature
  table.
- **Fair baselines.** All models are scored on exactly the same rows.
- **Time-based split.** Train < Jul 2013, validation Jul–Sep 2013 (early stopping, anomaly
  threshold), test Oct 2013 – Feb 2014.
- **SQL where it fits.** Cleaning, gridding, joins and household-day aggregation are DuckDB SQL
  running directly on CSV/Parquet; the API also uses DuckDB as its meter data store.

## API

```bash
uv run uvicorn meter_analysis.api.main:app      # interactive docs: http://localhost:8000/docs
```

| Endpoint | Description |
|---|---|
| `GET /health` | status + loaded model versions |
| `GET /households` | households with tariff, ACORN group, data range |
| `GET /forecast/{household_id}?date=YYYY-MM-DD` | 48 half-hourly forecasts + naive baseline + actuals and MAE (if known) |
| `POST /anomaly/score` | `{household_id, readings[48]}` → anomaly score, flag, threshold |

```bash
curl "localhost:8000/forecast/MAC000005?date=2013-11-12"
curl -X POST localhost:8000/anomaly/score -H 'Content-Type: application/json' \
     -d '{"household_id": "MAC000005", "readings": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}'
# {"anomaly_score":0.7127,"is_anomaly":true,"threshold":0.5018,"known_household":true}
```

Forecast latency ≈ 35 ms (DuckDB query + feature build + prediction).

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and a Kaggle API token (`~/.kaggle/access_token`).

```bash
uv sync
uv run python -m meter_analysis.data.download    # ~410 MB, selected files only
uv run python -m meter_analysis.data.prepare     # → data/processed/readings.parquet
uv run python -m meter_analysis.features         # → data/processed/features.parquet
uv run python -m meter_analysis.forecast.train   # ~3 min on 16 cores
uv run python -m meter_analysis.anomaly.train
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
uv run uvicorn meter_analysis.api.main:app
uv run pytest   # 38 tests; data/model-dependent ones skip until the steps above have run
```

## Project layout

```
sql/                      DuckDB SQL: cleaning, weather grid, household-day profiles
src/meter_analysis/
  config.py               paths, constants, split dates, MLflow names
  data/                   download.py, prepare.py
  features.py             lag / rolling / calendar / weather features, split, serving frame
  forecast/               baselines.py, train.py
  anomaly/                profiles.py, inject.py, model.py (MLflow pyfunc), train.py
  api/                    FastAPI app + pydantic schemas
  tracking.py             MLflow setup
tests/                    data, features (leakage), forecast, anomaly, API
notebooks/01_eda.ipynb    exploratory analysis
docs/                     results write-ups and figures
```

## Assumptions & limitations
- Actual weather stands in for a weather forecast (real deployments would use forecast data).
- `hh_mean_kwh` is computed on the training period, so training rows include their own target in
  that mean (minor in-train leakage; validation and test are unaffected).
- Anomaly evaluation relies on synthetic faults; "normal" days may contain real, unlabelled
  anomalies, so precision is pessimistic.
- Household-level forecasts only; feeder / substation aggregates would be far more predictable.

## Tech stack
Python 3.12 · uv · DuckDB · pandas · XGBoost · scikit-learn · MLflow · FastAPI · pydantic · pytest · ruff
