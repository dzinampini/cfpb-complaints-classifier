"""
Improvement over train-v4.py:
    Fixes the retired-class / pre-2018 CFPB taxonomy shift issue using a
    leak-free `training_filter` step driven solely by training timestamps:
    - Optional `min_train_date` cutoff (default: "2018-01-01") drops records from
      before CFPB's 2017 product taxonomy overhaul, removing obsolete historical
      categories and language while trimming training size.
    - Optional `drop_retired_classes` check (default: enabled, `active_within_years: 5`)
      automatically excludes any class with zero training records in the most
      recent N years of `training.csv` (e.g., `Other Financial Services`, last
      seen in 2017), preventing tempered class weights from forcing false
      predictions on retired categories that drag down Macro F1.
    - Configurable under an optional `training_filter` block in config.yaml,
      applied before gap-aware recency and tempered class weighting so `alpha`
      and `half_life_years` can be tuned cleanly across active classes only.
    Retains train-v2.py (no redundant TF-IDF transforms), train-v3.py (NumPy
    float32 dtype fix), and train-v4.py (gap-aware recency + tempered class
    sample weighting).

Usage example:
    python3 code/train-v5.py run-7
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

DATE_COL = "Date received"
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

DEFAULT_TRAINING_FILTER = {
    "min_train_date": "2018-01-01",
    "drop_retired_classes": True,
    "active_within_years": 5.0,
}

DEFAULT_SAMPLE_WEIGHTING = {
    "recency": {
        "enabled": True,
        "half_life_years": 2.0,
        "min_weight": 0.15,
        "gap_aware": True,
        "max_gap_days": 31,
    },
    "tempered_class_weight": {
        "enabled": True,
        "alpha": 0.35,
        "max_weight": 10.0,
    },
}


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


def get_training_filter_config(config: dict[str, Any]) -> dict[str, Any]:
    """Merge optional config['training_filter'] overrides with defaults."""
    merged = dict(DEFAULT_TRAINING_FILTER)
    user_cfg = config.get("training_filter")
    if isinstance(user_cfg, dict):
        merged.update(user_cfg)
    return merged


def get_sample_weighting_config(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Merge optional config['sample_weighting'] overrides with defaults."""
    user_cfg = config.get("sample_weighting") or {}
    merged = {}
    for section, defaults in DEFAULT_SAMPLE_WEIGHTING.items():
        section_cfg = dict(defaults)
        if isinstance(user_cfg.get(section), dict):
            section_cfg.update(user_cfg[section])
        merged[section] = section_cfg
    return merged


def filter_training_data(
    train_df: pd.DataFrame,
    filter_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Filter legacy pre-cutoff records and retired classes using training dates only."""
    df = train_df.copy()
    parsed_dates = pd.to_datetime(df[DATE_COL], errors="coerce")
    if parsed_dates.isna().any():
        missing_count = int(parsed_dates.isna().sum())
        raise ValueError(f"Found {missing_count} unparseable/missing '{DATE_COL}' values in training data.")

    initial_rows = len(df)
    initial_classes = set(df[TARGET_COL].unique())

    min_train_date = filter_cfg.get("min_train_date")
    if min_train_date is not None:
        cutoff = pd.Timestamp(str(min_train_date))
        keep_mask = parsed_dates >= cutoff
        dropped_by_date = int((~keep_mask).sum())
        df = df.loc[keep_mask]
        parsed_dates = parsed_dates.loc[keep_mask]
        dropped_classes_by_date = sorted(initial_classes - set(df[TARGET_COL].unique()))
        print(
            f"\nTraining date filter (>= {cutoff.date()}): "
            f"dropped {dropped_by_date:,} legacy rows ({len(df):,} remaining)"
        )
        if dropped_classes_by_date:
            print(f"  Classes absent after {cutoff.date()}: {dropped_classes_by_date}")

    if bool(filter_cfg.get("drop_retired_classes", False)) and not df.empty:
        active_within_years = float(filter_cfg.get("active_within_years", 5.0))
        if active_within_years <= 0:
            raise ValueError(
                f"training_filter.active_within_years must be > 0, got {active_within_years}"
            )
        max_date = parsed_dates.max()
        active_cutoff = max_date - pd.Timedelta(days=active_within_years * 365.25)
        last_seen_by_class = parsed_dates.groupby(df[TARGET_COL]).max()
        retired_classes = sorted(
            cls for cls, last_dt in last_seen_by_class.items() if last_dt < active_cutoff
        )
        if retired_classes:
            keep_mask = ~df[TARGET_COL].isin(retired_classes)
            dropped_retired = int((~keep_mask).sum())
            df = df.loc[keep_mask]
            print(
                f"Retired class filter (last seen before {active_cutoff.date()}): "
                f"dropped {retired_classes} ({dropped_retired:,} rows)"
            )
        else:
            print(
                f"Retired class filter (active since {active_cutoff.date()}): "
                "no additional retired classes found"
            )

    if df.empty:
        raise ValueError("All training rows were removed by training_filter; relax filter settings.")

    df = df.reset_index(drop=True)
    print(
        f"Training records after filtering: {len(df):,} / {initial_rows:,} "
        f"({df[TARGET_COL].nunique()} active classes)"
    )
    return df


def compute_recency_weights(
    dates: pd.Series,
    half_life_years: float,
    min_weight: float,
    gap_aware: bool,
    max_gap_days: int,
) -> tuple[np.ndarray, list[tuple[pd.Timestamp, pd.Timestamp, int]]]:
    """Compute exponential recency weights, optionally compressing missing-data gaps."""
    if half_life_years <= 0:
        raise ValueError(f"recency.half_life_years must be > 0, got {half_life_years}")
    if not (0.0 <= min_weight <= 1.0):
        raise ValueError(f"recency.min_weight must be in [0, 1], got {min_weight}")

    parsed = pd.to_datetime(dates, errors="coerce")
    if parsed.isna().any():
        missing_count = int(parsed.isna().sum())
        raise ValueError(f"Found {missing_count} unparseable/missing '{DATE_COL}' values in training data.")

    date_values = parsed.to_numpy(dtype="datetime64[ns]")
    unique_dates = np.sort(np.unique(date_values))

    detected_gaps: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []
    if len(unique_dates) == 1:
        age_years_per_unique = np.zeros(1, dtype=np.float64)
    else:
        diffs_days = np.diff(unique_dates) / np.timedelta64(1, "D")
        if gap_aware:
            gap_indices = np.where(diffs_days > max_gap_days)[0]
            for idx in gap_indices:
                detected_gaps.append((
                    pd.Timestamp(unique_dates[idx]),
                    pd.Timestamp(unique_dates[idx + 1]),
                    int(round(diffs_days[idx])),
                ))
            # Collapse missing-data outages (> max_gap_days) to 1 active day so the
            # period right before an outage does not suffer an artificial cliff.
            effective_diffs = np.where(diffs_days > max_gap_days, 1.0, diffs_days)
        else:
            effective_diffs = diffs_days

        active_pos = np.concatenate(([0.0], np.cumsum(effective_diffs)))
        age_years_per_unique = (active_pos[-1] - active_pos) / 365.25

    row_indices = np.searchsorted(unique_dates, date_values)
    row_age_years = age_years_per_unique[row_indices]

    decay = np.power(2.0, -row_age_years / float(half_life_years))
    weights = min_weight + (1.0 - min_weight) * decay
    return weights.astype(np.float64), detected_gaps


def compute_tempered_class_weights(
    y: pd.Series,
    alpha: float,
    max_weight: float | None,
) -> tuple[np.ndarray, dict[Any, float]]:
    """Compute tempered inverse-frequency class weights: (N / (K * N_c))^alpha."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"tempered_class_weight.alpha must be in [0, 1], got {alpha}")
    if max_weight is not None and max_weight <= 0:
        raise ValueError(f"tempered_class_weight.max_weight must be > 0, got {max_weight}")

    counts = y.value_counts()
    n_samples = len(y)
    n_classes = len(counts)

    class_weight_map: dict[Any, float] = {}
    for cls, count in counts.items():
        raw_weight = (n_samples / (n_classes * count)) ** float(alpha)
        if max_weight is not None:
            raw_weight = min(raw_weight, float(max_weight))
        class_weight_map[cls] = float(raw_weight)

    sample_class_weights = y.map(class_weight_map).to_numpy(dtype=np.float64)
    return sample_class_weights, class_weight_map


def compute_sample_weights(
    dates: pd.Series,
    y: pd.Series,
    sw_cfg: dict[str, dict[str, Any]],
) -> np.ndarray | None:
    """Combine enabled recency and tempered class weights into mean-1.0 sample weights."""
    recency_cfg = sw_cfg["recency"]
    class_cfg = sw_cfg["tempered_class_weight"]

    recency_enabled = bool(recency_cfg.get("enabled", False))
    class_enabled = bool(class_cfg.get("enabled", False))

    if not recency_enabled and not class_enabled:
        print("\nSample weighting: disabled (uniform weights)")
        return None

    weights = np.ones(len(y), dtype=np.float64)

    if recency_enabled:
        recency_w, detected_gaps = compute_recency_weights(
            dates=dates,
            half_life_years=float(recency_cfg["half_life_years"]),
            min_weight=float(recency_cfg["min_weight"]),
            gap_aware=bool(recency_cfg["gap_aware"]),
            max_gap_days=int(recency_cfg["max_gap_days"]),
        )
        weights *= recency_w
        print(
            f"\nRecency weighting enabled: half_life={recency_cfg['half_life_years']}y, "
            f"min_weight={recency_cfg['min_weight']}, gap_aware={recency_cfg['gap_aware']} "
            f"(max_gap_days={recency_cfg['max_gap_days']})"
        )
        print(f"  Recency weight range: min={recency_w.min():.4f}, mean={recency_w.mean():.4f}, max={recency_w.max():.4f}")
        if detected_gaps:
            print(f"  Compressed {len(detected_gaps)} missing-data gap(s):")
            for start_dt, end_dt, gap_days in detected_gaps:
                print(f"    {start_dt.date()} -> {end_dt.date()} ({gap_days} days)")

    if class_enabled:
        class_w, class_weight_map = compute_tempered_class_weights(
            y=y,
            alpha=float(class_cfg["alpha"]),
            max_weight=class_cfg.get("max_weight"),
        )
        weights *= class_w
        print(
            f"\nTempered class weighting enabled: alpha={class_cfg['alpha']}, "
            f"max_weight={class_cfg.get('max_weight')}"
        )
        for cls in sorted(class_weight_map):
            print(f"  {cls:35s}: {class_weight_map[cls]:.4f}")

    # Normalize to mean=1.0 so LogisticRegression's regularization strength C stays on the same scale
    weights /= weights.mean()
    print(
        f"\nCombined normalized sample_weight: "
        f"min={weights.min():.4f}, mean={weights.mean():.4f}, max={weights.max():.4f}"
    )
    return weights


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
    """Load config from run_dir, filter/weight training data, train, evaluate, and save artifacts."""
    config_path = run_dir / CONFIG_FILENAME
    config = load_config(config_path)
    filter_cfg = get_training_filter_config(config)
    sw_cfg = get_sample_weighting_config(config)

    train_file = data_dir / "training.csv"
    validation_file = data_dir / "validation.csv"

    print(f"Run directory:  {run_dir}")
    print(f"Config file:    {config_path}")
    print(f"Data directory: {data_dir}")

    print("\nLoading training data...")
    train = pd.read_csv(train_file, usecols=[DATE_COL, TEXT_COL, TARGET_COL])
    print("Raw training records:", f"{len(train):,}")

    train = filter_training_data(train, filter_cfg)

    print("\nLoading validation data...")
    validation = pd.read_csv(validation_file, usecols=[TEXT_COL, TARGET_COL])
    print("Validation records:", f"{len(validation):,}")

    X_train = train[TEXT_COL].astype(str)
    y_train = train[TARGET_COL]
    train_dates = train[DATE_COL]

    X_val = validation[TEXT_COL].astype(str)
    y_val = validation[TARGET_COL]

    print("\nBuilding ML pipeline from config.yaml...")
    model = build_pipeline_from_config(config)
    print(model)

    feature_pipeline = model[:-1]
    classifier = model[-1]

    if (
        sw_cfg["tempered_class_weight"].get("enabled")
        and getattr(classifier, "class_weight", None) is not None
    ):
        print(
            "\nWARNING: Both classifier.class_weight "
            f"({classifier.class_weight!r}) and tempered_class_weight are active; "
            "consider setting class_weight: null in config.yaml to avoid double-weighting."
        )

    sample_weights = compute_sample_weights(
        dates=train_dates,
        y=y_train,
        sw_cfg=sw_cfg,
    )

    print("\nStarting model training...")
    start_time = time.time()
    X_train_transformed = feature_pipeline.fit_transform(X_train, y_train)
    if sample_weights is not None:
        classifier.fit(X_train_transformed, y_train, sample_weight=sample_weights)
    else:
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
