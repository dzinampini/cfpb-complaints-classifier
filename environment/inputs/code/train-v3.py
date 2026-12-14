"""
Improvement over train-v2.py:
    Fixes the TfidfVectorizer dtype handling for YAML configs.
    In train-v2.py, `dtype: float32` in config.yaml is loaded as the string
    "float32", which scikit-learn rejects with a UserWarning and silently falls
    back to np.float64 (doubling sparse TF-IDF matrix memory). Here, string
    dtype values ("float16", "float32", "float64") are mapped to their actual
    NumPy type objects (e.g., np.float32) before instantiating TfidfVectorizer.
    Retains the train-v2.py improvement of avoiding redundant TF-IDF transforms.

Usage example:
    python3 code/train-v3.py run-1
"""

import argparse
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data" / "processed"
DEFAULT_RUNS_DIR = ROOT / "runs"

TEXT_COL = "Consumer complaint narrative"
TARGET_COL = "Normalised_Product"

CONFIG_FILENAME = "config.yaml"
RESULTS_FILENAME = "results.txt"
DEFAULT_MODEL_FILENAME = "tfidf_logistic_regression.joblib"

STEP_REGISTRY = {
    "TfidfVectorizer": TfidfVectorizer,
    "LogisticRegression": LogisticRegression,
}

DTYPE_REGISTRY = {
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
}

FLOAT_PARAM_NAMES = {"C", "alpha", "tol", "l1_ratio", "max_df"}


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


def normalize_step_params(step_type: str, params: dict[str, Any]) -> dict[str, Any]:
    """Convert YAML-loaded parameter values into scikit-learn-compatible Python types."""
    normalized = dict(params)

    if step_type == "TfidfVectorizer":
        if "ngram_range" in normalized and isinstance(normalized["ngram_range"], list):
            normalized["ngram_range"] = tuple(int(v) for v in normalized["ngram_range"])
        if "dtype" in normalized and isinstance(normalized["dtype"], str):
            dtype_key = normalized["dtype"].lower()
            if dtype_key not in DTYPE_REGISTRY:
                supported = ", ".join(sorted(DTYPE_REGISTRY))
                raise ValueError(
                    f"Unsupported TfidfVectorizer dtype '{normalized['dtype']}'. "
                    f"Supported types: {supported}"
                )
            normalized["dtype"] = DTYPE_REGISTRY[dtype_key]

    # PyYAML (YAML 1.1) parses scientific notation without a decimal (e.g. '1e-4') as str
    for key in FLOAT_PARAM_NAMES:
        if key in normalized and isinstance(normalized[key], str):
            try:
                normalized[key] = float(normalized[key])
            except ValueError:
                pass

    return normalized


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate a run's config.yaml file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict) or "model" not in config:
        raise ValueError(f"Invalid config format in {config_path}: missing top-level 'model' section.")

    return config


def build_pipeline_from_config(config: dict[str, Any]) -> Pipeline:
    """Construct a scikit-learn Pipeline from the parsed YAML configuration."""
    model_cfg = config["model"]
    model_type = model_cfg.get("type")
    if model_type != "Pipeline":
        raise ValueError(f"Unsupported model type '{model_type}'. Expected 'Pipeline'.")

    steps_cfg = model_cfg.get("steps")
    if not isinstance(steps_cfg, list) or not steps_cfg:
        raise ValueError("Config 'model.steps' must be a non-empty list of pipeline steps.")

    pipeline_steps = []
    for step in steps_cfg:
        step_name = step.get("name")
        step_type = step.get("type")
        step_params = step.get("parameters") or {}

        if not step_name or not step_type:
            raise ValueError(f"Each pipeline step must specify 'name' and 'type'. Got: {step}")

        if step_type not in STEP_REGISTRY:
            supported = ", ".join(sorted(STEP_REGISTRY))
            raise ValueError(
                f"Unsupported step type '{step_type}' for step '{step_name}'. "
                f"Supported types: {supported}"
            )

        estimator_cls = STEP_REGISTRY[step_type]
        normalized_params = normalize_step_params(step_type, step_params)
        pipeline_steps.append((step_name, estimator_cls(**normalized_params)))

    return Pipeline(pipeline_steps)


def train_and_evaluate(
    run_dir: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    model_filename: str = DEFAULT_MODEL_FILENAME,
) -> None:
    """Load config from run_dir, train model, evaluate on validation, and save artifacts to run_dir."""
    config_path = run_dir / CONFIG_FILENAME
    config = load_config(config_path)

    train_file = data_dir / "training.csv"
    validation_file = data_dir / "validation.csv"

    print(f"Run directory:  {run_dir}")
    print(f"Config file:    {config_path}")
    print(f"Data directory: {data_dir}")

    print("\nLoading training data...")
    train = pd.read_csv(train_file, usecols=[TEXT_COL, TARGET_COL])
    print("Training records:", f"{len(train):,}")

    print("\nLoading validation data...")
    validation = pd.read_csv(validation_file, usecols=[TEXT_COL, TARGET_COL])
    print("Validation records:", f"{len(validation):,}")

    X_train = train[TEXT_COL].astype(str)
    y_train = train[TARGET_COL]

    X_val = validation[TEXT_COL].astype(str)
    y_val = validation[TARGET_COL]

    print("\nBuilding ML pipeline from config.yaml...")
    model = build_pipeline_from_config(config)
    print(model)

    feature_pipeline = model[:-1]
    classifier = model[-1]

    print("\nStarting model training...")
    start_time = time.time()
    X_train_transformed = feature_pipeline.fit_transform(X_train, y_train)
    classifier.fit(X_train_transformed, y_train)
    training_time = time.time() - start_time

    print("\nTraining completed.")
    print("Training time:", round(training_time / 60, 2), "minutes")

    print("\nRunning validation predictions...")
    start_time = time.time()
    X_val_transformed = feature_pipeline.transform(X_val)
    y_pred = classifier.predict(X_val_transformed)
    inference_time = time.time() - start_time

    accuracy = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)

    train_probabilities = classifier.predict_proba(X_train_transformed)
    validation_probabilities = classifier.predict_proba(X_val_transformed)

    train_loss = log_loss(y_train, train_probabilities, labels=model.classes_)
    validation_loss = log_loss(y_val, validation_probabilities, labels=model.classes_)

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Weighted F1:", round(weighted_f1, 4))
    print("Training log loss:", round(train_loss, 4))
    print("Validation log loss:", round(validation_loss, 4))
    print("Validation prediction time:", round(inference_time, 2), "seconds")

    report = classification_report(
        y_val,
        y_pred,
        zero_division=0,
    )
    print("\nClassification Report:\n")
    print(report)

    cm = confusion_matrix(y_val, y_pred, labels=model.classes_)
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)

    fig, ax = plt.subplots(figsize=(14, 12))
    display.plot(ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False)
    plt.title("Validation Confusion Matrix")
    plt.tight_layout()
    cm_path = run_dir / "validation_confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(["Training", "Validation"], [train_loss, validation_loss])
    plt.ylabel("Log Loss")
    plt.title("Training vs Validation Log Loss")
    plt.tight_layout()
    loss_plot_path = run_dir / "training_validation_loss.png"
    plt.savefig(loss_plot_path, dpi=200)
    plt.close()

    model_path = run_dir / model_filename
    joblib.dump(model, model_path)

    results_path = run_dir / RESULTS_FILENAME
    with open(results_path, "w", encoding="utf-8") as file:
        file.write(report)
        file.write("\n\nAccuracy: " + str(accuracy))
        file.write("\nMacro F1: " + str(macro_f1))
        file.write("\nWeighted F1: " + str(weighted_f1))
        file.write("\nTraining log loss: " + str(train_loss))
        file.write("\nValidation log loss: " + str(validation_loss))
        file.write("\nTraining time: " + str(training_time))
        file.write("\nInference time: " + str(inference_time))
        file.write("\n")

    print("\nModel saved to:", model_path)
    print("Results saved to:", results_path)
    print("Plots saved to:", run_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + Logistic Regression model using config.yaml in a run folder."
    )
    parser.add_argument(
        "run_dir_pos",
        nargs="?",
        default=None,
        help="Run folder name (e.g. 'run-1') or path (e.g. 'environment/inputs/runs/run-1') containing config.yaml.",
    )
    parser.add_argument(
        "--run-dir",
        dest="run_dir_flag",
        default=None,
        help="Run folder name or path containing config.yaml (alternative to positional argument).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory containing training.csv and validation.csv (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_FILENAME,
        help=f"Output filename for saved model inside run folder (default: {DEFAULT_MODEL_FILENAME})",
    )
    args = parser.parse_args()

    run_dir_arg = args.run_dir_flag or args.run_dir_pos
    if not run_dir_arg:
        parser.error("Please specify a run folder containing config.yaml (e.g. 'run-1' or '--run-dir runs/run-1').")
    args.run_dir_arg = run_dir_arg
    return args


if __name__ == "__main__":
    args = parse_args()
    resolved_run_dir = resolve_run_dir(args.run_dir_arg)
    train_and_evaluate(
        run_dir=resolved_run_dir,
        data_dir=args.data_dir,
        model_filename=args.model_name,
    )
