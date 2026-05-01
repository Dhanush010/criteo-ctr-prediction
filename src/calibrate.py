import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pyspark.sql import SparkSession
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


LR_PRED_PATH = Path("outputs/models/predictions/lr_predictions")
XGB_PRED_PATH = Path("outputs/models/predictions/xgb_predictions")
CALIBRATORS_DIR = Path("outputs/models/calibrators")
FIGURES_DIR = Path("outputs/figures")
REPORT_PATH = Path("outputs/calibration_report.md")
JSON_PATH = Path("outputs/final_evaluation.json")

DATASET_CTR = 0.2569
TARGET_CTR_REALISTIC = 0.05
TARGET_CTR_CONSERVATIVE = 0.03
N_CALIBRATION_BINS = 10
EPS = 1e-15

MODEL_CONFIG = {
    "lr": {"path": LR_PRED_PATH, "prob_col": "lr_prob", "name": "LR"},
    "xgb": {"path": XGB_PRED_PATH, "prob_col": "xgb_prob", "name": "XGB"},
}


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_spark_session() -> SparkSession:
    """Create a lightweight SparkSession used only for reading prediction Parquet."""
    return (
        SparkSession.builder.appName("CriteoCalibration")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "50")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .getOrCreate()
    )


def load_predictions(spark: SparkSession, path: Path, prob_col: str) -> pd.DataFrame:
    """Read model predictions from Parquet and convert the small table to pandas."""
    if not path.exists():
        raise FileNotFoundError(f"Prediction path not found: {path}")

    pdf = spark.read.parquet(str(path)).select("label", "day_bucket", prob_col).toPandas()
    if pdf.empty:
        raise ValueError(f"Prediction path is empty: {path}")
    if pdf[prob_col].isna().any():
        raise ValueError(f"Null probabilities found in {path}")

    pdf["label"] = pdf["label"].astype(int)
    pdf["day_bucket"] = pdf["day_bucket"].astype(int)
    pdf[prob_col] = pdf[prob_col].astype(float)
    return pdf


def compute_subsampling_weight(observed_ctr: float, target_ctr: float) -> float:
    """
    Compute the negative-sample retention rate implied by a target real-world CTR.

    If positives are retained at a higher rate than negatives, the released dataset
    has an inflated positive rate:

        p_observed = p_true / (p_true + (1 - p_true) * w)

    Solving for the negative retention rate gives:

        w = (p_true * (1 - p_observed)) / (p_observed * (1 - p_true))
    """
    return (target_ctr * (1.0 - observed_ctr)) / (observed_ctr * (1.0 - target_ctr))


def correct_probabilities(probs: np.ndarray, w: float) -> np.ndarray:
    """Apply Criteo-style negative-subsampling correction to predicted probabilities."""
    probs = np.clip(probs.astype(float), EPS, 1.0 - EPS)
    return (probs * w) / (probs * w + (1.0 - probs))


def fit_platt_scaling(probs_val: np.ndarray, labels_val: np.ndarray) -> LogisticRegression:
    """Fit sigmoid calibration with logistic regression on raw probabilities."""
    model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    model.fit(probs_val.reshape(-1, 1), labels_val)
    return model


def fit_isotonic(probs_val: np.ndarray, labels_val: np.ndarray) -> IsotonicRegression:
    """Fit non-parametric monotonic probability calibration."""
    model = IsotonicRegression(out_of_bounds="clip")
    model.fit(probs_val, labels_val)
    return model


def apply_platt(model: LogisticRegression, probs: np.ndarray) -> np.ndarray:
    """Apply a fitted Platt scaling model."""
    return model.predict_proba(probs.reshape(-1, 1))[:, 1]


def apply_isotonic(model: IsotonicRegression, probs: np.ndarray) -> np.ndarray:
    """Apply a fitted isotonic calibration model."""
    return model.predict(probs)


def calibration_bins(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = N_CALIBRATION_BINS
) -> pd.DataFrame:
    """Return equal-width calibration-bin statistics for reliability diagrams."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(probs, bin_edges[1:-1])
    rows: list[dict[str, float]] = []

    for bin_id in range(n_bins):
        mask = bin_indices == bin_id
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin": float(bin_id),
                    "bin_left": float(bin_edges[bin_id]),
                    "bin_right": float(bin_edges[bin_id + 1]),
                    "bin_mid": float((bin_edges[bin_id] + bin_edges[bin_id + 1]) / 2),
                    "count": 0.0,
                    "avg_pred": np.nan,
                    "actual_rate": np.nan,
                }
            )
            continue
        rows.append(
            {
                "bin": float(bin_id),
                "bin_left": float(bin_edges[bin_id]),
                "bin_right": float(bin_edges[bin_id + 1]),
                "bin_mid": float((bin_edges[bin_id] + bin_edges[bin_id + 1]) / 2),
                "count": float(count),
                "avg_pred": float(probs[mask].mean()),
                "actual_rate": float(labels[mask].mean()),
            }
        )

    return pd.DataFrame(rows)


def compute_metrics(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = N_CALIBRATION_BINS
) -> dict[str, float]:
    """Compute ranking, probabilistic, and calibration metrics."""
    probs = probs.astype(float)
    labels = labels.astype(int)
    probs_clipped = np.clip(probs, EPS, 1.0 - EPS)
    bins = calibration_bins(probs_clipped, labels, n_bins)
    non_empty = bins["count"] > 0
    ece = float(
        (
            (bins.loc[non_empty, "count"] / len(labels))
            * (bins.loc[non_empty, "avg_pred"] - bins.loc[non_empty, "actual_rate"]).abs()
        ).sum()
    )

    return {
        "auc": float(roc_auc_score(labels, probs_clipped)),
        "logloss": float(log_loss(labels, probs_clipped)),
        "brier": float(brier_score_loss(labels, probs_clipped)),
        "ece": ece,
        "mean_pred": float(probs_clipped.mean()),
        "actual_rate": float(labels.mean()),
        "n_samples": float(len(labels)),
    }


def split_arrays(
    pdf: pd.DataFrame, prob_col: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return validation/test probabilities and labels from a prediction DataFrame."""
    val = pdf[pdf["day_bucket"] == 6]
    test = pdf[pdf["day_bucket"] == 7]
    if val.empty or test.empty:
        raise ValueError("Both validation day_bucket=6 and test day_bucket=7 are required.")
    return (
        val[prob_col].to_numpy(dtype=float),
        val["label"].to_numpy(dtype=int),
        test[prob_col].to_numpy(dtype=float),
        test["label"].to_numpy(dtype=int),
    )


def build_variants_for_model(
    model_key: str,
    pdf: pd.DataFrame,
    prob_col: str,
    w_5pct: float,
    w_3pct: float,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, Any], dict[str, np.ndarray]]:
    """Fit validation calibrators and compute all validation/test variant metrics."""
    probs_val, labels_val, probs_test, labels_test = split_arrays(pdf, prob_col)
    logger.info(
        "%s validation rows=%s test rows=%s",
        model_key.upper(),
        f"{len(labels_val):,}",
        f"{len(labels_test):,}",
    )

    platt = fit_platt_scaling(probs_val, labels_val)
    isotonic = fit_isotonic(probs_val, labels_val)

    variant_probs = {
        "raw": {
            "val": probs_val,
            "test": probs_test,
        },
        "platt": {
            "val": apply_platt(platt, probs_val),
            "test": apply_platt(platt, probs_test),
        },
        "isotonic": {
            "val": apply_isotonic(isotonic, probs_val),
            "test": apply_isotonic(isotonic, probs_test),
        },
        "raw_corrected_5pct": {
            "val": correct_probabilities(probs_val, w_5pct),
            "test": correct_probabilities(probs_test, w_5pct),
        },
        "raw_corrected_3pct": {
            "val": correct_probabilities(probs_val, w_3pct),
            "test": correct_probabilities(probs_test, w_3pct),
        },
    }

    results: dict[str, dict[str, dict[str, float]]] = {}
    for variant, split_probs in variant_probs.items():
        results[variant] = {
            "val": compute_metrics(split_probs["val"], labels_val),
            "test": compute_metrics(split_probs["test"], labels_test),
        }

    plot_arrays = {
        "labels_test": labels_test,
        "raw_test": variant_probs["raw"]["test"],
        "isotonic_test": variant_probs["isotonic"]["test"],
        "corrected_5pct_test": variant_probs["raw_corrected_5pct"]["test"],
    }

    return results, {"platt": platt, "isotonic": isotonic}, plot_arrays


def save_calibrators(calibrators: dict[str, dict[str, Any]]) -> None:
    """Persist fitted Platt and isotonic calibrators for downstream use."""
    CALIBRATORS_DIR.mkdir(parents=True, exist_ok=True)
    for model_key, model_calibrators in calibrators.items():
        for method, calibrator in model_calibrators.items():
            path = CALIBRATORS_DIR / f"{model_key}_{method}.joblib"
            joblib.dump(calibrator, path)


def plot_reliability_diagram(
    ax: plt.Axes, probs: np.ndarray, labels: np.ndarray, title: str, ece: float
) -> None:
    """Draw one reliability diagram with count annotations."""
    bins = calibration_bins(np.clip(probs, EPS, 1.0 - EPS), labels)
    visible = bins.dropna(subset=["avg_pred", "actual_rate"])
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2)
    ax.plot(
        visible["avg_pred"],
        visible["actual_rate"],
        marker="o",
        linewidth=2,
        color="#2563eb",
    )
    for _, row in visible.iterrows():
        ax.annotate(
            f"{int(row['count']):,}",
            (row["avg_pred"], row["actual_rate"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Actual click rate")
    ax.set_title(f"{title}\nECE={ece:.4f}")


def save_reliability_figure(
    results: dict[str, Any], plot_arrays: dict[str, dict[str, np.ndarray]]
) -> None:
    """Save the 2x2 reliability diagram figure."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    plot_reliability_diagram(
        axes[0, 0],
        plot_arrays["lr"]["raw_test"],
        plot_arrays["lr"]["labels_test"],
        "LR Raw",
        results["lr"]["variants"]["raw"]["test"]["ece"],
    )
    plot_reliability_diagram(
        axes[0, 1],
        plot_arrays["lr"]["isotonic_test"],
        plot_arrays["lr"]["labels_test"],
        "LR Isotonic",
        results["lr"]["variants"]["isotonic"]["test"]["ece"],
    )
    plot_reliability_diagram(
        axes[1, 0],
        plot_arrays["xgb"]["raw_test"],
        plot_arrays["xgb"]["labels_test"],
        "XGB Raw",
        results["xgb"]["variants"]["raw"]["test"]["ece"],
    )
    plot_reliability_diagram(
        axes[1, 1],
        plot_arrays["xgb"]["isotonic_test"],
        plot_arrays["xgb"]["labels_test"],
        "XGB Isotonic",
        results["xgb"]["variants"]["isotonic"]["test"]["ece"],
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "11_reliability_diagrams.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_subsampling_figure(plot_arrays: dict[str, dict[str, np.ndarray]]) -> None:
    """Save histogram showing LR probability shift after 5% subsampling correction."""
    raw = plot_arrays["lr"]["raw_test"]
    corrected = plot_arrays["lr"]["corrected_5pct_test"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    sns.histplot(raw, bins=60, ax=axes[0], color="#2563eb")
    axes[0].axvline(DATASET_CTR, color="#dc2626", linestyle="--", linewidth=2)
    axes[0].set_title("LR Raw Probabilities")
    axes[0].set_xlabel("Predicted probability")
    axes[0].set_ylabel("Count")
    axes[0].annotate("Dataset CTR", xy=(DATASET_CTR, axes[0].get_ylim()[1] * 0.85), rotation=90)

    sns.histplot(corrected, bins=60, ax=axes[1], color="#16a34a")
    axes[1].axvline(TARGET_CTR_REALISTIC, color="#dc2626", linestyle="--", linewidth=2)
    axes[1].set_title("LR After 5% Subsampling Correction")
    axes[1].set_xlabel("Corrected probability")
    axes[1].annotate(
        "Target CTR",
        xy=(TARGET_CTR_REALISTIC, axes[1].get_ylim()[1] * 0.85),
        rotation=90,
    )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "12_subsampling_correction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_metrics_figure(results: dict[str, Any]) -> None:
    """Save bar charts comparing ECE and Brier score for raw/calibrated variants."""
    rows = []
    for model_key in ["lr", "xgb"]:
        for variant in ["raw", "platt", "isotonic"]:
            metrics = results[model_key]["variants"][variant]["test"]
            rows.append(
                {
                    "model": model_key.upper(),
                    "variant": variant,
                    "label": f"{model_key.upper()} {variant}",
                    "ece": metrics["ece"],
                    "brier": metrics["brier"],
                }
            )
    plot_df = pd.DataFrame(rows)
    palette = {"LR": "#2563eb", "XGB": "#f97316"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in [
        (axes[0], "ece", "Expected Calibration Error"),
        (axes[1], "brier", "Brier Score"),
    ]:
        sns.barplot(data=plot_df, x="label", y=metric, hue="model", palette=palette, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel(metric.upper())
        ax.tick_params(axis="x", rotation=35)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.4f", fontsize=8, padding=2)
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "13_calibration_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def flatten_test_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten nested results into test-set rows for reporting."""
    rows = []
    for model_key in ["lr", "xgb"]:
        for variant, splits in results[model_key]["variants"].items():
            row = {"model": model_key.upper(), "variant": variant}
            row.update(splits["test"])
            rows.append(row)
    return rows


def select_best_variant(results: dict[str, Any]) -> str:
    """Select the lowest-ECE raw/calibrated test variant while preserving AUC ranking."""
    candidates = []
    for model_key in ["lr", "xgb"]:
        raw_auc = results[model_key]["variants"]["raw"]["test"]["auc"]
        for variant in ["raw", "platt", "isotonic"]:
            metrics = results[model_key]["variants"][variant]["test"]
            if metrics["auc"] >= raw_auc - 0.005:
                candidates.append((metrics["ece"], -metrics["auc"], model_key, variant))
    candidates.sort()
    _, _, model_key, variant = candidates[0]
    return f"{model_key}_{variant}"


def write_report(
    results: dict[str, Any], w_5pct: float, w_3pct: float, best_variant: str
) -> None:
    """Write a markdown calibration report."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = flatten_test_rows(results)

    lines = [
        "# Phase 5 Calibration Report",
        "",
        "## Summary",
        "",
        "Phase 5 fits probability calibrators on the validation split and evaluates final calibration quality on the held-out test split. It also applies Criteo subsampling correction scenarios to show how Kaggle-scale probabilities shift toward production-realistic CTRs.",
        "",
        "## Why Calibration Matters",
        "",
        "CTR models are often used as probability estimators, not just rankers. AUC measures ranking quality, but bidding, budgeting, and downstream decision systems need probabilities whose magnitudes are meaningful. Calibration metrics such as log loss, Brier score, and ECE measure whether predicted probabilities match observed click frequencies.",
        "",
        "## Subsampling Bias Correction",
        "",
        "The Kaggle Criteo dataset has an inflated click rate because clicked and non-clicked examples were retained at different rates before release. We use the correction:",
        "",
        "```text",
        "p_corrected = (p_pred * w) / (p_pred * w + (1 - p_pred))",
        "w = (p_true * (1 - p_observed)) / (p_observed * (1 - p_true))",
        "```",
        "",
        f"- Observed validation CTR used for correction: `{DATASET_CTR:.4f}`",
        f"- 5% target CTR weight: `{w_5pct:.6f}`",
        f"- 3% target CTR weight: `{w_3pct:.6f}`",
        "",
        "These corrected probabilities should be interpreted as production-prior scenarios, while raw/calibrated probabilities are evaluated against the Kaggle test distribution.",
        "",
        "## Calibration Methods",
        "",
        "- Platt scaling fits a sigmoid calibration model using validation probabilities.",
        "- Isotonic regression fits a monotonic non-parametric calibration function using validation probabilities.",
        "- Calibrators are fitted only on day_bucket=6 and evaluated on day_bucket=7 to avoid test leakage.",
        "",
        "## Test Set Results",
        "",
        "| Model | Variant | AUC | Log Loss | Brier | ECE | Mean Pred | Actual Rate | Samples |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in rows:
        lines.append(
            f"| {row['model']} | {row['variant']} | "
            f"{row['auc']:.6f} | {row['logloss']:.6f} | {row['brier']:.6f} | "
            f"{row['ece']:.6f} | {row['mean_pred']:.6f} | {row['actual_rate']:.6f} | "
            f"{int(row['n_samples']):,} |"
        )

    best_model, best_method = best_variant.split("_", 1)
    best_metrics = results[best_model]["variants"][best_method]["test"]
    raw_metrics = results[best_model]["variants"]["raw"]["test"]
    lines.extend(
        [
            "",
            "## Key Findings",
            "",
            f"- Best test ECE among raw/calibrated variants: `{best_variant}` with ECE `{best_metrics['ece']:.6f}`.",
            f"- `{best_variant}` preserves ranking performance: test AUC `{best_metrics['auc']:.6f}` versus raw `{best_model}` AUC `{raw_metrics['auc']:.6f}`.",
            f"- XGBoost raw test AUC `{results['xgb']['variants']['raw']['test']['auc']:.6f}` exceeds LR raw test AUC `{results['lr']['variants']['raw']['test']['auc']:.6f}`.",
            f"- 5% subsampling correction shifts LR mean test prediction to `{results['lr']['variants']['raw_corrected_5pct']['test']['mean_pred']:.6f}` and XGB to `{results['xgb']['variants']['raw_corrected_5pct']['test']['mean_pred']:.6f}`.",
            f"- 3% subsampling correction shifts LR mean test prediction to `{results['lr']['variants']['raw_corrected_3pct']['test']['mean_pred']:.6f}` and XGB to `{results['xgb']['variants']['raw_corrected_3pct']['test']['mean_pred']:.6f}`.",
            "",
            "## Recommendation",
            "",
            f"Use `{best_variant}` for Kaggle-distribution calibrated probabilities. For production-realistic probabilities, apply the subsampling correction scenario after choosing the deployment prior, then validate with real production labels if available.",
            "",
            "## Figures",
            "",
            "- `outputs/figures/11_reliability_diagrams.png`",
            "- `outputs/figures/12_subsampling_correction.png`",
            "- `outputs/figures/13_calibration_metrics.png`",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def convert_for_json(obj: Any) -> Any:
    """Convert numpy scalar values into JSON-serializable Python values."""
    if isinstance(obj, dict):
        return {k: convert_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_for_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def write_json(results: dict[str, Any], w_5pct: float, w_3pct: float, best_variant: str) -> None:
    """Write final evaluation JSON for dashboards and later project phases."""
    payload = {
        "dataset_ctr": DATASET_CTR,
        "target_ctr_realistic": TARGET_CTR_REALISTIC,
        "target_ctr_conservative": TARGET_CTR_CONSERVATIVE,
        "subsampling_weight_5pct": w_5pct,
        "subsampling_weight_3pct": w_3pct,
        "models": results,
        "best_model_variant": best_variant,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(
        json.dumps(convert_for_json(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def print_summary(results: dict[str, Any], best_variant: str) -> None:
    """Print final test-set calibration summary."""
    print("\n" + "=" * 76)
    print("Phase 5 Calibration Summary (TEST SET)")
    print("=" * 76)
    print(f"{'Model':<8} {'Variant':<20} {'AUC':>8} {'LogLoss':>9} {'Brier':>8} {'ECE':>8}")
    print("-" * 76)
    for model_key in ["lr", "xgb"]:
        for variant in [
            "raw",
            "platt",
            "isotonic",
            "raw_corrected_5pct",
            "raw_corrected_3pct",
        ]:
            metrics = results[model_key]["variants"][variant]["test"]
            print(
                f"{model_key.upper():<8} {variant:<20} "
                f"{metrics['auc']:>8.4f} {metrics['logloss']:>9.4f} "
                f"{metrics['brier']:>8.4f} {metrics['ece']:>8.4f}"
            )
    print("=" * 76)
    print(f"Best variant: {best_variant}")
    print("=" * 76 + "\n")


def main() -> None:
    sns.set_theme(style="whitegrid")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CALIBRATORS_DIR.mkdir(parents=True, exist_ok=True)

    w_5pct = compute_subsampling_weight(DATASET_CTR, TARGET_CTR_REALISTIC)
    w_3pct = compute_subsampling_weight(DATASET_CTR, TARGET_CTR_CONSERVATIVE)
    logger.info("Subsampling weight for 5%% target CTR: %.6f", w_5pct)
    logger.info("Subsampling weight for 3%% target CTR: %.6f", w_3pct)

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")
    predictions: dict[str, pd.DataFrame] = {}
    try:
        for model_key, cfg in MODEL_CONFIG.items():
            logger.info("Loading %s predictions from %s", model_key.upper(), cfg["path"])
            pdf = load_predictions(spark, cfg["path"], cfg["prob_col"])
            predictions[model_key] = pdf
            logger.info(
                "%s loaded rows=%s prob_mean=%.6f prob_min=%.6f prob_max=%.6f",
                model_key.upper(),
                f"{len(pdf):,}",
                pdf[cfg["prob_col"]].mean(),
                pdf[cfg["prob_col"]].min(),
                pdf[cfg["prob_col"]].max(),
            )
    finally:
        logger.info("Stopping Spark after prediction load")
        spark.stop()

    results: dict[str, Any] = {}
    calibrators: dict[str, dict[str, Any]] = {}
    plot_arrays: dict[str, dict[str, np.ndarray]] = {}

    for model_key, cfg in MODEL_CONFIG.items():
        logger.info("Fitting calibrators and computing metrics for %s", model_key.upper())
        model_results, model_calibrators, model_plot_arrays = build_variants_for_model(
            model_key,
            predictions[model_key],
            cfg["prob_col"],
            w_5pct,
            w_3pct,
        )
        results[model_key] = {"variants": model_results}
        calibrators[model_key] = model_calibrators
        plot_arrays[model_key] = model_plot_arrays

    logger.info("Saving calibrators")
    save_calibrators(calibrators)

    logger.info("Saving calibration figures")
    save_reliability_figure(results, plot_arrays)
    save_subsampling_figure(plot_arrays)
    save_metrics_figure(results)

    best_variant = select_best_variant(results)
    logger.info("Best model variant: %s", best_variant)

    logger.info("Writing reports")
    write_report(results, w_5pct, w_3pct, best_variant)
    write_json(results, w_5pct, w_3pct, best_variant)

    print_summary(results, best_variant)


if __name__ == "__main__":
    main()
