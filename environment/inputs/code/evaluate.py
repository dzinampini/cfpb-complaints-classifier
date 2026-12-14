"""Model evaluation module and standalone CLI for validation and held-out testing splits.
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import load_data
import tfidf


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = load_data.DEFAULT_DATA_DIR
DEFAULT_RUNS_DIR = ROOT / "runs"
DEFAULT_MODEL_FILENAME = "tfidf_logistic_regression.joblib"


def resolve_run_dir(run_dir_arg: str) -> Path:
    """Resolve a run folder path from a direct path, path under ROOT, or run name under runs/."""
    raw_path = Path(run_dir_arg)
    candidates = [
        raw_path,
        ROOT / raw_path,
        DEFAULT_RUNS_DIR / raw_path,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()

    checked = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Run folder '{run_dir_arg}' not found. Checked: {checked}"
    )


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
    inference_time: float,
) -> dict[str, Any]:
    """Compute classification metrics, log loss, report, and confusion matrix."""
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    loss = float(log_loss(y_true, probabilities, labels=classes))
    report = classification_report(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    return {
        "n_samples": int(len(y_true)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "log_loss": loss,
        "inference_time": float(inference_time),
        "classification_report": report,
        "confusion_matrix": cm,
        "classes": classes,
    }


def evaluate_model_on_split(
    model: Pipeline,
    X_texts: pd.Series,
    y_true: pd.Series,
    X_transformed: spmatrix | None = None,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Transform (once, if not already cached), predict, and compute all metrics on a split.

    The TF-IDF transform runs in ``n_jobs`` parallel processes (default: all cores);
    output is identical to a serial transform.
    """
    feature_pipeline = model[:-1]
    classifier = model[-1]

    start_time = time.time()
    if X_transformed is None:
        X_transformed = tfidf.transform_features(feature_pipeline, X_texts, n_jobs=n_jobs)
    y_pred = classifier.predict(X_transformed)
    inference_time = time.time() - start_time

    probabilities = classifier.predict_proba(X_transformed)
    return evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        probabilities=probabilities,
        classes=model.classes_,
        inference_time=inference_time,
    )


def save_confusion_matrix_plot(
    cm: np.ndarray,
    classes: np.ndarray,
    output_path: Path,
    title: str,
) -> Path:
    """Render and save a confusion matrix PNG."""
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    fig, ax = plt.subplots(figsize=(14, 12))
    display.plot(ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def save_loss_comparison_plot(
    losses: dict[str, float],
    output_path: Path,
    title: str = "Training vs Validation Log Loss",
) -> Path:
    """Render and save a bar chart comparing log loss across splits."""
    plt.figure(figsize=(8, 5))
    plt.bar(list(losses.keys()), list(losses.values()))
    plt.ylabel("Log Loss")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def save_results_report(
    metrics: dict[str, Any],
    output_path: Path,
    split_name: str,
    train_loss: float | None = None,
    training_time: float | None = None,
) -> Path:
    """Write human-readable classification report and scalar metrics to a text file."""
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(metrics["classification_report"])
        file.write("\n\nAccuracy: " + str(metrics["accuracy"]))
        file.write("\nMacro F1: " + str(metrics["macro_f1"]))
        file.write("\nWeighted F1: " + str(metrics["weighted_f1"]))
        if train_loss is not None:
            file.write("\nTraining log loss: " + str(train_loss))
        loss_label = f"{split_name.capitalize()} log loss"
        file.write(f"\n{loss_label}: " + str(metrics["log_loss"]))
        if training_time is not None:
            file.write("\nTraining time: " + str(training_time))
        file.write("\nInference time: " + str(metrics["inference_time"]))
        file.write("\n")
    return output_path


def save_metrics_json(
    metrics: dict[str, Any],
    output_path: Path,
    split_name: str,
    run_name: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save structured scalar metrics to JSON for automated run comparison."""
    payload: dict[str, Any] = {
        "run_name": run_name,
        "split": split_name,
        "n_samples": metrics["n_samples"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "log_loss": metrics["log_loss"],
        "inference_time_seconds": metrics["inference_time"],
        "classes": [str(c) for c in metrics["classes"]],
    }
    if extra:
        payload.update(extra)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    return output_path


def run_saved_model_evaluation(
    run_dir: Path,
    split: str = "testing",
    data_dir: Path = DEFAULT_DATA_DIR,
    model_filename: str = DEFAULT_MODEL_FILENAME,
    logger: logging.Logger | None = None,
) -> dict[str, dict[str, Any]]:
    """Load a saved run model and evaluate it on validation, testing, or both splits."""
    log = logger or logging.getLogger(__name__)
    model_path = run_dir / model_filename
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model not found: {model_path}")

    log.info("Loading model from %s...", model_path)
    model: Pipeline = joblib.load(model_path)

    target_splits = ["validation", "testing"] if split == "both" else [split]
    all_results: dict[str, dict[str, Any]] = {}

    for sp in target_splits:
        canonical = "testing" if sp in ("test", "testing") else "validation"
        log.info("Loading %s dataset from %s...", canonical, data_dir)
        df = load_data.load_split(canonical, data_dir=data_dir, include_date=False)
        X = df[load_data.TEXT_COL].astype(str)
        y = df[load_data.TARGET_COL]
        log.info("Evaluating %s (%s records)...", canonical, f"{len(df):,}")

        metrics = evaluate_model_on_split(model=model, X_texts=X, y_true=y)
        all_results[canonical] = metrics

        cm_path = run_dir / f"{canonical}_confusion_matrix.png"
        save_confusion_matrix_plot(
            cm=metrics["confusion_matrix"],
            classes=metrics["classes"],
            output_path=cm_path,
            title=f"{canonical.capitalize()} Confusion Matrix",
        )

        report_filename = "test_results.txt" if canonical == "testing" else "results.txt"
        report_path = save_results_report(
            metrics=metrics,
            output_path=run_dir / report_filename,
            split_name=canonical,
        )

        json_filename = "test_metrics.json" if canonical == "testing" else "validation_metrics.json"
        json_path = save_metrics_json(
            metrics=metrics,
            output_path=run_dir / json_filename,
            split_name=canonical,
            run_name=run_dir.name,
        )

        log.info("=" * 60)
        log.info("%s RESULTS (%s)", canonical.upper(), run_dir.name)
        log.info("=" * 60)
        log.info("Accuracy:       %.4f", metrics["accuracy"])
        log.info("Macro F1:       %.4f", metrics["macro_f1"])
        log.info("Weighted F1:    %.4f", metrics["weighted_f1"])
        log.info("Log Loss:       %.4f", metrics["log_loss"])
        log.info("Inference time: %.2f seconds", metrics["inference_time"])
        log.info("Classification Report:\n%s", metrics["classification_report"])
        log.info("Saved report:   %s", report_path)
        log.info("Saved JSON:     %s", json_path)
        log.info("Saved plot:     %s", cm_path)

    return all_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained model on validation.csv, held-out testing.csv, or both."
    )
    parser.add_argument(
        "run_dir_pos",
        nargs="?",
        default=None,
        help="Run folder name (e.g. 'run-8') or path containing the saved model.",
    )
    parser.add_argument(
        "--run-dir",
        dest="run_dir_flag",
        default=None,
        help="Run folder name or path containing the saved model (alternative to positional argument).",
    )
    parser.add_argument(
        "--split",
        choices=["validation", "testing", "test", "both"],
        default="testing",
        help="Dataset split to evaluate (default: testing).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory containing validation.csv and testing.csv (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_FILENAME,
        help=f"Model filename inside run folder (default: {DEFAULT_MODEL_FILENAME})",
    )
    args = parser.parse_args()
    run_dir_arg = args.run_dir_flag or args.run_dir_pos
    if not run_dir_arg:
        parser.error("Please specify a run folder (e.g. 'run-8' or '--run-dir runs/run-8').")
    args.run_dir_arg = run_dir_arg
    return args


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args()
    resolved = resolve_run_dir(args.run_dir_arg)
    run_saved_model_evaluation(
        run_dir=resolved,
        split=args.split,
        data_dir=args.data_dir,
        model_filename=args.model_name,
    )
