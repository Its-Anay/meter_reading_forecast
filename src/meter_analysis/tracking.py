"""MLflow setup shared by all training scripts."""

import mlflow

from meter_analysis.config import MLFLOW_ARTIFACT_ROOT, MLFLOW_TRACKING_URI


def setup_mlflow(experiment: str) -> str:
    """Point MLflow at the local SQLite store and select (or create) `experiment`.

    Artifacts go to mlartifacts/<experiment>/. Returns the experiment id.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        location = (MLFLOW_ARTIFACT_ROOT / experiment).as_uri()
        exp_id = mlflow.create_experiment(experiment, artifact_location=location)
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id
