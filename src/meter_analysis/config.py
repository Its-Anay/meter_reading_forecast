"""Project-wide paths and constants. Single source of truth — import from here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Paths
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
READINGS_PATH = PROCESSED_DIR / "readings.parquet"
SQL_DIR = ROOT / "sql"
REPORTS_DIR = ROOT / "reports"

# Source data
KAGGLE_DATASET = "jeanmidev/smart-meters-in-london"
# Blocks are sorted by ACORN group (Affluent 0-43, Comfortable 43-74, Adversity 74-110);
# pick two per group for a representative sample (~300 households).
BLOCKS = [5, 25, 50, 65, 85, 100]
MIN_COVERAGE = 0.80  # drop households with fewer non-missing readings over their active span

# Time series
FREQ = "30min"
SLOTS_PER_DAY = 48
HORIZON = 48  # day-ahead: all lag/rolling features must be shifted >= HORIZON
SEASON_WEEK = 336

# Time-based split (inclusive start, exclusive end)
TRAIN_END = "2013-07-01"
VAL_END = "2013-10-01"
TEST_END = "2014-02-28"

# MLflow
MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
MLFLOW_ARTIFACT_ROOT = ROOT / "mlartifacts"
FORECAST_EXPERIMENT = "load_forecasting"
ANOMALY_EXPERIMENT = "anomaly_detection"
FORECAST_MODEL_NAME = "load_forecaster"
ANOMALY_MODEL_NAME = "anomaly_detector"
MODEL_ALIAS = "champion"

RANDOM_SEED = 42
