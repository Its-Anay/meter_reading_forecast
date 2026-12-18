"""Train + evaluate the Isolation Forest on household-day profiles; log and register in MLflow.

Run: uv run python -m meter_analysis.anomaly.train
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from meter_analysis import config, tracking
from meter_analysis.anomaly.inject import KINDS, inject_dataset
from meter_analysis.anomaly.model import READING_COLS, AnomalyDetector
from meter_analysis.anomaly.profiles import (
    align_baselines,
    household_baselines,
    load_daily_profiles,
    profile_features,
    to_matrix,
)

FIG_DIR = config.ROOT / "docs" / "figures"
DOC_PATH = config.ROOT / "docs" / "anomaly_results.md"
N_ESTIMATORS = 300
MAX_SAMPLES = 2048  # larger than the default 256: resolves thin tails better (tried 256/2048/16384)
FRAC_PER_KIND = 0.02
VAL_SEED, TEST_SEED = config.RANDOM_SEED + 1, config.RANDOM_SEED + 2
COLORS = {"normal": "#9aa0a6", "spike": "#d55e00", "theft_drop": "#0072b2",
          "flatline": "#009e73", "zero_gap": "#cc79a7"}  # fmt: skip


def split_days(days: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train / val / test household-days by date (see config)."""
    d = days["day"]
    t, v, e = (pd.Timestamp(x) for x in (config.TRAIN_END, config.VAL_END, config.TEST_END))
    return {"train": days[d < t], "val": days[(d >= t) & (d < v)], "test": days[(d >= v) & (d < e)]}


def score_days(forest, baselines, household_ids, x) -> np.ndarray:
    """Anomaly score (higher = more anomalous)."""
    feats = profile_features(x, align_baselines(baselines, household_ids))
    return -forest.score_samples(feats)


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Score threshold maximizing F1 (flag if score >= threshold)."""
    p, r, thr = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thr[np.argmax(f1)])


def evaluate(labels: np.ndarray, score: np.ndarray, thr: float) -> dict[str, float]:
    """Overall metrics, recall per kind and false-positive rate on 'normal' days."""
    y = labels != "normal"
    pred = score >= thr
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    m = {
        "precision": p, "recall": r, "f1": f1,
        "roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score),
        "fpr": pred[~y].mean(),
    }  # fmt: skip
    for k in KINDS:
        m[f"recall_{k}"] = pred[labels == k].mean()
    return {k: float(v) for k, v in m.items()}


def plot_scores(score, labels, thr, path: Path) -> None:
    """Score distributions per label with the decision threshold."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.linspace(score.min(), np.quantile(score, 0.9995), 80)
    for k in ["normal", *KINDS]:
        ax.hist(np.clip(score[labels == k], None, bins[-1]), bins=bins, density=True,
                alpha=0.55 if k == "normal" else 0.6, color=COLORS[k], label=k)  # fmt: skip
    ax.axvline(thr, color="k", ls="--", label=f"threshold {thr:.3f}")
    ax.set(xlabel="anomaly score (higher = more anomalous)", ylabel="density", yscale="log",
           title="Isolation Forest scores on test days, by injected anomaly kind")  # fmt: skip
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_examples(orig, mod, labels, hh_profiles, path: Path) -> None:
    """One injected example per kind vs the household mean profile."""
    fig, axes = plt.subplots(1, len(KINDS), figsize=(14, 3.4), sharex=True)
    t = np.arange(48) / 2
    for ax, k in zip(axes, KINDS, strict=True):
        i = int(np.flatnonzero(labels == k)[0])
        ax.plot(t, hh_profiles[i], color=COLORS["normal"], ls="--", label="household mean")
        ax.plot(t, orig[i], color="#444", lw=1, label="original day")
        ax.plot(t, mod[i], color=COLORS[k], lw=2, label=f"injected {k}")
        ax.set(title=k, xlabel="hour of day")
    axes[0].set_ylabel("kWh / half-hour")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def retry(fn, tries: int = 8):
    """Retry a short MLflow write while the shared SQLite db is locked."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if "locked" not in str(e).lower() or i == tries - 1:
                raise
            time.sleep(2 + 2 * i)


def write_doc(m: dict[str, float], n: dict[str, int], thr: float) -> None:
    """Write docs/anomaly_results.md from the test metrics."""
    rec = " | ".join(f"{m[f'recall_{k}']:.3f}" for k in KINDS)
    DOC_PATH.write_text(
        f"""# Anomaly detection results

**Setup.** Unit = household-day with all 48 readings ({n["train"]:,} train / {n["val"]:,} val /
{n["test"]:,} test days, split by date). Eight household-relative features (day vs the household's
own train-period median/mean profile) feed an Isolation Forest ({N_ESTIMATORS} trees,
max_samples {MAX_SAMPLES}) fit on unmodified train days. No labels exist, so synthetic faults
(2% of days per kind, 8% total) are injected into val (threshold maximizing F1: {thr:.4f}) and
test (different seed).
Test: precision {m["precision"]:.3f}, recall {m["recall"]:.3f}, F1 {m["f1"]:.3f},
ROC-AUC {m["roc_auc"]:.3f}, PR-AUC {m["pr_auc"]:.3f}, FPR on normal days {m["fpr"]:.3f}.

| Kind | spike | theft_drop | flatline | zero_gap |
|---|---|---|---|---|
| Recall | {rec} |

**Observations.**
{OBSERVATIONS}

**Limitations.** "Normal" days may contain real, unlabelled anomalies (label noise), so precision
is pessimistic. Injected faults are idealised; real faults are subtler.

**Utility.** `theft_drop` = revenue protection (under-reporting / meter bypass); `flatline` and
`zero_gap` = meter-fault and comms-failure detection; `spike` = metering errors or unusual load.
"""
    )


OBSERVATIONS = """\
1. `zero_gap` and `flatline` are easy: long zero runs / identical-value runs are extreme on
   `zero_frac` / `max_flat_run`, which almost never occur in normal days.
2. `theft_drop` is nearly undetectable: a day scaled to 15-40% looks like an ordinary
   low-usage day (household away, holiday) because the shape (profile_corr, cv) is unchanged.
   It needs multi-day context (sustained drop vs recent level), not one day in isolation.
3. `spike` is hard: 1-3 slots at 5-10x often stay within the household's natural peak variability
   (`peak_ratio`, `max_jump_ratio` have heavy tails), especially for households with spiky loads."""


def main() -> None:
    t0 = time.time()
    days = load_daily_profiles()
    parts = split_days(days)
    n = {k: len(v) for k, v in parts.items()}
    print("household-days:", n)

    baselines = household_baselines(days)
    x_tr = to_matrix(parts["train"]["readings"])
    f_tr = profile_features(x_tr, align_baselines(baselines, parts["train"]["household_id"]))
    forest = IsolationForest(
        n_estimators=N_ESTIMATORS,
        max_samples=MAX_SAMPLES,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    ).fit(f_tr)

    def inject_eval(name, seed):
        x = to_matrix(parts[name]["readings"])
        xm, labels = inject_dataset(x, seed, FRAC_PER_KIND)
        return x, xm, labels, parts[name]["household_id"].to_numpy()

    _, xv, lv, hv = inject_eval("val", VAL_SEED)
    sv = score_days(forest, baselines, hv, xv)
    thr = best_threshold(lv != "normal", sv)

    x_te, xt, lt, ht = inject_eval("test", TEST_SEED)
    st = score_days(forest, baselines, ht, xt)
    metrics = evaluate(lt, st, thr)
    val_metrics = {f"val_{k}": v for k, v in evaluate(lv, sv, thr).items()}

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    f1p, f2p = FIG_DIR / "anomaly_score_by_kind.png", FIG_DIR / "anomaly_examples.png"
    plot_scores(st, lt, thr, f1p)
    prof = align_baselines(baselines, ht)[[f"p{i}" for i in range(48)]].to_numpy()
    plot_examples(x_te, xt, lt, prof, f2p)
    write_doc(metrics, n, thr)

    model = AnomalyDetector(forest, baselines, thr)
    example = pd.DataFrame(x_te[:3], columns=READING_COLS)
    example.insert(0, "household_id", ht[:3])
    signature = infer_signature(example, model.predict(None, example))

    tracking.setup_mlflow(config.ANOMALY_EXPERIMENT)

    def log_run():
        with mlflow.start_run(run_name="isolation_forest"):
            mlflow.log_params({
                "n_estimators": N_ESTIMATORS, "max_samples": MAX_SAMPLES,
                "seed": config.RANDOM_SEED,
                "frac_per_kind": FRAC_PER_KIND, "threshold": thr,
                "n_train_days": n["train"], "n_val_days": n["val"], "n_test_days": n["test"],
                "features": ",".join(model.feature_names),
            })  # fmt: skip
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()} | val_metrics)
            for p in (f1p, f2p, DOC_PATH):
                mlflow.log_artifact(str(p))
            return mlflow.pyfunc.log_model(
                name="model",
                python_model=model,
                signature=signature,
                input_example=example,
                registered_model_name=config.ANOMALY_MODEL_NAME,
            )

    info = retry(log_run)
    client = MlflowClient()
    version = info.registered_model_version
    retry(
        lambda: client.set_registered_model_alias(
            config.ANOMALY_MODEL_NAME, config.MODEL_ALIAS, version
        )
    )

    print(f"\nthreshold={thr:.4f}  (val F1 {val_metrics['val_f1']:.3f})")
    print(pd.Series(metrics, name="test").round(3).to_string())
    print(f"registered {config.ANOMALY_MODEL_NAME} v{version} @{config.MODEL_ALIAS}; "
          f"{time.time() - t0:.0f}s")  # fmt: skip


if __name__ == "__main__":
    main()
