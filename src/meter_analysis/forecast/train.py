"""Train baselines + global XGBoost, log to MLflow, register the champion model."""

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.xgboost  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402

from meter_analysis import config  # noqa: E402
from meter_analysis.features import CATEGORIES, FEATURE_COLS, FEATURES_PATH, TARGET, split  # noqa: E402
from meter_analysis.forecast.baselines import evaluate, naive_1d, naive_7d  # noqa: E402
from meter_analysis.tracking import setup_mlflow  # noqa: E402

FIG_DIR = config.ROOT / "docs" / "figures"
RESULTS_MD = config.ROOT / "docs" / "forecast_results.md"
PARAMS = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "enable_categorical": True,
    "n_jobs": -1,
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "max_depth": 8,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "early_stopping_rounds": 50,
    "random_state": config.RANDOM_SEED,
}
BASELINES = {"naive_1d": naive_1d, "naive_7d": naive_7d}


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load features, split by time, keep rows with a target; test needs both lags too."""
    df = pd.read_parquet(FEATURES_PATH)
    for col, cats in CATEGORIES.items():
        df[col] = pd.Categorical(df[col], categories=cats)
    train, val, test = (d.dropna(subset=[TARGET]) for d in split(df))
    test = test.dropna(subset=["lag_48", "lag_336"])
    return train, val, test


def log_metrics(prefix: str, y, yhat) -> dict[str, float]:
    m = evaluate(y, yhat)
    mlflow.log_metrics({f"{prefix}_{k}": v for k, v in m.items()})
    return m


def save_fig(fig, name: str) -> None:
    """Save to docs/figures and log to the active MLflow run."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(path))


def plot_mae_by_slot(test: pd.DataFrame, preds: dict[str, pd.Series]) -> pd.Series:
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, p in preds.items():
        s = (test[TARGET] - p).abs().groupby(test["slot"]).mean()
        ax.plot(s.index / 2, s.values, label=name)
        if name == "xgboost":
            by_slot = s
    ax.set(xlabel="hour of day", ylabel="test MAE (kWh)", title="Test MAE by half-hour slot")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "forecast_mae_by_slot.png")
    return by_slot


def plot_example(test: pd.DataFrame, preds: dict[str, pd.Series]) -> None:
    """Actual vs xgboost vs naive_7d for two households over one test week."""
    start = pd.Timestamp("2013-11-04")  # a Monday
    wk = test[(test["ts"] >= start) & (test["ts"] < start + pd.Timedelta(days=7))]
    hids = sorted(wk["household_id"].unique())[:: max(1, wk["household_id"].nunique() // 2)][:2]
    fig, axes = plt.subplots(len(hids), 1, figsize=(11, 3.5 * len(hids)), sharex=True)
    for ax, hid in zip(axes, hids, strict=True):
        m = wk["household_id"] == hid
        ax.plot(wk.loc[m, "ts"], wk.loc[m, TARGET], label="actual", color="black", lw=1.2)
        ax.plot(wk.loc[m, "ts"], preds["xgboost"][wk.index[m]], label="xgboost", lw=1)
        ax.plot(wk.loc[m, "ts"], preds["naive_7d"][wk.index[m]], label="naive_7d", lw=1, alpha=0.7)
        ax.set(ylabel="kWh / half-hour", title=hid)
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)
    fig.suptitle("Day-ahead forecast, one test week")
    save_fig(fig, "forecast_example.png")


def plot_importance(model: xgb.XGBRegressor) -> pd.Series:
    imp = pd.Series(model.get_booster().get_score(importance_type="gain")).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values)
    ax.set(xlabel="gain", title="XGBoost feature importance (gain)")
    save_fig(fig, "forecast_feature_importance.png")
    return imp.sort_values(ascending=False)


def write_report(table: pd.DataFrame, by_slot: pd.Series, imp: pd.Series, info: dict) -> None:
    best = by_slot.idxmax() / 2
    top = ", ".join(imp.index[:3])
    lines = [
        "# Day-ahead load forecast: results",
        "",
        "**Setup.** One global XGBoost model over 300 households, predicting each half-hour of the",
        "next day. Lags/rolling features are shifted >= 48 steps. Split: train < 2013-07-01, val",
        "Jul-Sep 2013 (early stopping), test Oct 2013 - Feb 2014. All models scored on the same",
        f"{info['n_test']:,} test rows (target, lag_48 and lag_336 all present).",
        "",
        "| model | MAE | RMSE | WAPE |",
        "|---|---|---|---|",
        *[f"| {n} | {r.mae:.4f} | {r.rmse:.4f} | {r.wape:.3f} |" for n, r in table.iterrows()],
        "",
        f"XGBoost improves WAPE by {info['improvement']:.1f}% over the best baseline"
        f" ({info['best_baseline']}). Best iteration: {info['best_iteration']}.",
        "",
        "**Observations**",
        f"- Errors peak around {best:.1f}h (evening peak), where load is highest and noisiest.",
        "- Night-time MAE is low for every model; the gap between models is mostly in the evening.",
        "- Naive baselines copy one past day, so they inherit its noise (see the example plot);",
        "  xgboost predictions are smoother, blending lags and rolling stats.",
        f"- Gain importance is led by: {top}.",
        "- Sharp individual-household spikes remain unpredictable; xgboost under-predicts them.",
        "",
        "**Limitations**",
        "- Actual temperature is used as a stand-in for a weather forecast (optimistic).",
        "- `hh_mean_kwh` is computed on the train period, so it includes train rows' own targets",
        "  (minor in-train target leakage); val/test are unaffected.",
    ]
    RESULTS_MD.write_text("\n".join(lines) + "\n")


def main() -> None:
    setup_mlflow(config.FORECAST_EXPERIMENT)
    train, val, test = load_splits()
    print(f"rows: train={len(train):,} val={len(val):,} test={len(test):,}")
    y = test[TARGET]
    preds: dict[str, pd.Series] = {}
    results: dict[str, dict] = {}

    for name, fn in BASELINES.items():
        with mlflow.start_run(run_name=name):
            preds[name] = fn(test)
            results[name] = log_metrics("test", y, preds[name])

    t0 = time.time()
    model = xgb.XGBRegressor(**PARAMS)
    model.fit(
        train[FEATURE_COLS], train[TARGET], eval_set=[(val[FEATURE_COLS], val[TARGET])], verbose=100
    )
    train_time = time.time() - t0
    print(f"training time: {train_time:.0f}s, best_iteration={model.best_iteration}")

    with mlflow.start_run(run_name="xgboost"):
        mlflow.log_params({k: v for k, v in PARAMS.items() if k != "n_jobs"})
        mlflow.log_params({"n_train_rows": len(train), "n_test_rows": len(test)})
        mlflow.log_metrics({"best_iteration": model.best_iteration, "train_seconds": train_time})
        log_metrics("val", val[TARGET], model.predict(val[FEATURE_COLS]))
        preds["xgboost"] = pd.Series(model.predict(test[FEATURE_COLS]), index=test.index)
        results["xgboost"] = log_metrics("test", y, preds["xgboost"])

        by_slot = plot_mae_by_slot(test, preds)
        plot_example(test, preds)
        imp = plot_importance(model)

        sample = test[FEATURE_COLS].head(5)
        info = mlflow.xgboost.log_model(
            model,
            name="model",
            signature=infer_signature(sample, model.predict(sample)),
            input_example=sample,
            registered_model_name=config.FORECAST_MODEL_NAME,
        )
        client = MlflowClient()
        client.set_registered_model_alias(
            config.FORECAST_MODEL_NAME, config.MODEL_ALIAS, info.registered_model_version
        )

    table = pd.DataFrame(results).T[["mae", "rmse", "wape"]]
    print(table.round(4).to_string())
    best_base = table.loc[list(BASELINES), "wape"].idxmin()
    improvement = 100 * (1 - table.loc["xgboost", "wape"] / table.loc[best_base, "wape"])
    print(f"xgboost WAPE improvement over {best_base}: {improvement:.1f}%")
    print("top features:", ", ".join(imp.index[:5]))
    write_report(
        table,
        by_slot,
        imp,
        {
            "n_test": len(test),
            "improvement": improvement,
            "best_baseline": best_base,
            "best_iteration": model.best_iteration,
        },
    )


if __name__ == "__main__":
    main()
