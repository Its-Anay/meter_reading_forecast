"""MLflow pyfunc wrapper around the Isolation Forest + household baselines."""

import mlflow.pyfunc
import numpy as np
import pandas as pd

from meter_analysis.anomaly.profiles import FEATURES, align_baselines, profile_features
from meter_analysis.config import SLOTS_PER_DAY

READING_COLS = [f"r{i}" for i in range(SLOTS_PER_DAY)]


class AnomalyDetector(mlflow.pyfunc.PythonModel):
    """Input: household_id + r0..r47. Output: anomaly_score (higher = more anomalous), is_anomaly.

    Households not seen in training fall back to the global median baseline.
    """

    def __init__(self, forest, baselines: pd.DataFrame, threshold: float):
        self.forest = forest
        self.baselines = baselines
        self.threshold = float(threshold)
        self.feature_names = list(FEATURES)

    def score(self, household_ids, readings: np.ndarray) -> np.ndarray:
        """Anomaly scores for (n, 48) readings."""
        b = align_baselines(self.baselines, household_ids)
        feats = profile_features(readings, b)[self.feature_names]
        return -self.forest.score_samples(feats)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        scores = self.score(
            model_input["household_id"].to_numpy(), model_input[READING_COLS].to_numpy(float)
        )
        return pd.DataFrame({"anomaly_score": scores, "is_anomaly": scores >= self.threshold})
