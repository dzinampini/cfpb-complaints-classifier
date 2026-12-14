"""Train and evaluate the CFPB complaint classification pipeline from a run folder's config.yaml.

Improvement over train-v5.py:
    Cleans CFPB redaction placeholder tokens (XX, XXX, XXXX, XXXXXXXX, etc.)
    inside TfidfVectorizer, supports lower min_df (default 3) + higher
    max_iter (default 400), and adds full step-by-step logging, live solver
    iteration progress tracking, and structured JSONL execution traces:
    - Redaction token filtering: applies a pickle-safe `token_pattern`
      (`(?u)\\b(?![xX]{2,}\\b)\\w\\w+\\b`) when `clean_redactions` is enabled
      (default: True, unless an explicit `token_pattern` is provided in
      config.yaml). This removes ~6,200+ garbage `xxxx`/`xx` unigrams and
      bigrams from the TF-IDF vocabulary and applies automatically at inference
      time when loading the saved `.joblib` Pipeline, while preserving real
      words containing 'x' (e.g. 'experian', 'equifax', 'exxon', 'tax').
    - Updated defaults when omitted from config.yaml: `min_df: 3` (retains
      rare discriminative phrases for low-count classes like Debt/Credit
      Management, Consumer Lending, Vehicle Loan, and Student Loan) and
      `max_iter: 400` (gives lbfgs room to converge past the previous 200-iter
      cap). Explicit values in config.yaml always take precedence.
    - Step-by-step training logs & structured JSONL traces:
      * Human-readable live log written to `runs/<run-folder>/training.log`
        (and streamed to console), capturing every pipeline stage, elapsed
        times, peak RSS memory, warnings, solver output, metrics, and errors.
      * Live per-iteration training progress: hooks scikit-learn 1.10's native
        `FitCallback` on `solver="lbfgs"` (without altering convergence or
        pickling custom classes) to log iteration number (`iter k/max_iter`),
        elapsed time, s/iter, max ETA, weight norm `||w||`, and step delta
        `delta_w` every `--log-every` iterations (default: 10), while also
        capturing `Epoch` output for `saga`.
      * Timestamped structured JSONL execution traces archived under
        `logs/traces/<run-folder>_<YYYYMMDD_HHMMSS>.jsonl` (customizable via
        `--trace-dir`), including `solver_iteration` checkpoints.
    Retains train-v2.py (no redundant TF-IDF transforms), train-v3.py (NumPy
    float32 dtype fix), train-v4.py (gap-aware recency + tempered class
    weighting), and train-v5.py (pre-2018 / retired-class training filter).

Usage example:
    python3 code/train-v6.py run-8
"""

import argparse
import contextlib
import io
import json
import logging
import os
import resource
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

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

try:
    from sklearn.callback import FitCallback as _SklearnFitCallback
except ImportError:
    _SklearnFitCallback = None


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data" / "processed"
DEFAULT_RUNS_DIR = ROOT / "runs"
DEFAULT_TRACE_DIR = ROOT / "logs" / "traces"

DATE_COL = "Date received"
TEXT_COL = "Consumer complaint narrative"
TARGET_COL = "Normalised_Product"

CONFIG_FILENAME = "config.yaml"
LOG_FILENAME = "training.log"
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

REDACTION_FREE_TOKEN_PATTERN = r"(?u)\b(?![xX]{2,}\b)\w\w+\b"
DEFAULT_CLEAN_REDACTIONS = True
DEFAULT_TFIDF_MIN_DF = 3
DEFAULT_LOGREG_MAX_ITER = 400
DEFAULT_LOG_EVERY_ITERS = 10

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

TOTAL_STEPS = 10


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _peak_rss_mb() -> float:
    """Return process peak resident set size in megabytes (macOS & Linux compatible)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


def setup_logging(log_path: Path) -> logging.Logger:
    """Configure console + file logging for runs/<run-folder>/training.log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("train_v6")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    # Bind to sys.__stdout__ so solver stdout/stderr capture never recurses
    console_handler = logging.StreamHandler(sys.__stdout__)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logging.captureWarnings(True)
    warnings_logger = logging.getLogger("py.warnings")
    warnings_logger.setLevel(logging.WARNING)
    warnings_logger.propagate = False
    for handler in list(warnings_logger.handlers):
        warnings_logger.removeHandler(handler)
    warnings_logger.addHandler(file_handler)
    warnings_logger.addHandler(console_handler)

    return logger


class _LoggerLineStream(io.TextIOBase):
    """Line-buffered stream forwarding stdout/stderr lines (e.g. solver verbose output) to a logger."""

    def __init__(self, logger: logging.Logger, level: int, prefix: str) -> None:
        self._logger = logger
        self._level = level
        self._prefix = prefix
        self._buffer = ""

    def write(self, text: str) -> int:
        if not text:
            return 0
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            stripped = line.rstrip()
            if stripped:
                self._logger.log(self._level, "%s%s", self._prefix, stripped)
        return len(text)

    def flush(self) -> None:
        stripped = self._buffer.rstrip()
        if stripped:
            self._logger.log(self._level, "%s%s", self._prefix, stripped)
        self._buffer = ""


@contextlib.contextmanager
def capture_solver_output(logger: logging.Logger, prefix: str = "[solver] ") -> Iterator[None]:
    """Redirect Python stdout/stderr lines into training.log while classifier.fit runs."""
    stdout_stream = _LoggerLineStream(logger, logging.INFO, prefix)
    stderr_stream = _LoggerLineStream(logger, logging.INFO, prefix)
    with contextlib.redirect_stdout(stdout_stream), contextlib.redirect_stderr(stderr_stream):
        try:
            yield
        finally:
            stdout_stream.flush()
            stderr_stream.flush()


class TraceRecorder:
    """Append-only structured JSONL execution trace writer stored under logs/traces/."""

    def __init__(self, trace_path: Path, run_name: str, trace_id: str, logger: logging.Logger) -> None:
        self.trace_path = trace_path
        self.run_name = run_name
        self.trace_id = trace_id
        self.logger = logger
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.trace_path, "w", encoding="utf-8")

    def emit(self, event: str, **fields: Any) -> None:
        """Write a single flushed JSONL trace record."""
        record = {
            "timestamp_utc": _utc_now_iso(),
            "trace_id": self.trace_id,
            "run_name": self.run_name,
            "event": event,
            "peak_rss_mb": _peak_rss_mb(),
            **fields,
        }
        self._file.write(json.dumps(record, default=str) + "\n")
        self._file.flush()

    @contextlib.contextmanager
    def step(self, name: str, index: int, total: int = TOTAL_STEPS) -> Iterator[dict[str, Any]]:
        """Log and trace a numbered pipeline stage with timing, peak RSS, and error capture."""
        details: dict[str, Any] = {}
        self.logger.info("=" * 60)
        self.logger.info("[Step %d/%d] Starting: %s", index, total, name)
        self.emit("step_start", step_index=index, total_steps=total, step=name, status="running")
        t0 = time.time()
        try:
            yield details
        except Exception as exc:
            elapsed = round(time.time() - t0, 4)
            tb = traceback.format_exc()
            self.logger.error(
                "[Step %d/%d] FAILED: %s after %.2fs (%s: %s)",
                index,
                total,
                name,
                elapsed,
                type(exc).__name__,
                exc,
            )
            self.emit(
                "step_error",
                step_index=index,
                total_steps=total,
                step=name,
                status="failed",
                duration_seconds=elapsed,
                error_type=type(exc).__name__,
                error_message=str(exc),
                traceback=tb,
                details=details,
            )
            raise
        else:
            elapsed = round(time.time() - t0, 4)
            self.logger.info(
                "[Step %d/%d] Completed: %s (%.2fs | peak RSS: %.1f MB)",
                index,
                total,
                name,
                elapsed,
                _peak_rss_mb(),
            )
            self.emit(
                "step_end",
                step_index=index,
                total_steps=total,
                step=name,
                status="ok",
                duration_seconds=elapsed,
                details=details,
            )

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


if _SklearnFitCallback is not None:

    class LbfgsProgressCallback(_SklearnFitCallback):
        """Log live L-BFGS iteration progress without altering convergence or saved pickles."""

        def __init__(
            self,
            max_iter: int,
            log_every: int,
            logger: logging.Logger,
            trace: TraceRecorder,
        ) -> None:
            self.max_iter = max_iter
            self.log_every = max(1, int(log_every))
            self.logger = logger
            self.trace = trace
            self.iteration = 0
            self.start_time = time.time()
            self._prev_coef: np.ndarray | None = None

        def on_fit_task_end(
            self,
            estimator,
            context,
            *,
            X=None,
            y=None,
            fitted_estimator=None,
        ) -> bool:
            if getattr(context, "task_name", None) != "lbfgs-iter" or fitted_estimator is None:
                return False

            self.iteration += 1
            now = time.time()
            if self.iteration == 1 or self.iteration % self.log_every == 0 or self.iteration == self.max_iter:
                coef = fitted_estimator.coef_
                coef_norm = float(np.linalg.norm(coef))
                delta_w: float | None = None
                if self._prev_coef is not None:
                    delta_w = float(np.linalg.norm(coef - self._prev_coef))
                self._prev_coef = coef.copy()

                elapsed = now - self.start_time
                sec_per_iter = elapsed / self.iteration
                max_eta = sec_per_iter * max(0, self.max_iter - self.iteration)
                delta_str = f"{delta_w:.4f}" if delta_w is not None else "n/a"

                self.logger.info(
                    "[lbfgs] iter %4d/%d | elapsed=%7.1fs (%.2fs/it, max_eta=%.1fs) | ||w||=%.4f | delta_w=%s",
                    self.iteration,
                    self.max_iter,
                    elapsed,
                    sec_per_iter,
                    max_eta,
                    coef_norm,
                    delta_str,
                )
                self.trace.emit(
                    "solver_iteration",
                    solver="lbfgs",
                    iteration=self.iteration,
                    max_iter=self.max_iter,
                    elapsed_seconds=round(elapsed, 3),
                    sec_per_iter=round(sec_per_iter, 4),
                    coef_norm=round(coef_norm, 6),
                    delta_w=round(delta_w, 6) if delta_w is not None else None,
                )
            return False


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

        clean_redactions = normalized.pop("clean_redactions", DEFAULT_CLEAN_REDACTIONS)
        if clean_redactions and "token_pattern" not in normalized:
            normalized["token_pattern"] = REDACTION_FREE_TOKEN_PATTERN

        normalized.setdefault("min_df", DEFAULT_TFIDF_MIN_DF)

    elif step_type == "LogisticRegression":
        normalized.setdefault("max_iter", DEFAULT_LOGREG_MAX_ITER)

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
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter legacy pre-cutoff records and retired classes using training dates only."""
    df = train_df.copy()
    parsed_dates = pd.to_datetime(df[DATE_COL], errors="coerce")
    if parsed_dates.isna().any():
        missing_count = int(parsed_dates.isna().sum())
        raise ValueError(f"Found {missing_count} unparseable/missing '{DATE_COL}' values in training data.")

    initial_rows = len(df)
    initial_classes = set(df[TARGET_COL].unique())
    stats: dict[str, Any] = {
        "initial_rows": initial_rows,
        "dropped_by_date": 0,
        "dropped_classes_by_date": [],
        "dropped_retired_classes": [],
        "dropped_retired_rows": 0,
    }

    min_train_date = filter_cfg.get("min_train_date")
    if min_train_date is not None:
        cutoff = pd.Timestamp(str(min_train_date))
        keep_mask = parsed_dates >= cutoff
        dropped_by_date = int((~keep_mask).sum())
        df = df.loc[keep_mask]
        parsed_dates = parsed_dates.loc[keep_mask]
        dropped_classes_by_date = sorted(initial_classes - set(df[TARGET_COL].unique()))
        stats["min_train_date"] = str(cutoff.date())
        stats["dropped_by_date"] = dropped_by_date
        stats["dropped_classes_by_date"] = dropped_classes_by_date
        logger.info(
            "Training date filter (>= %s): dropped %s legacy rows (%s remaining)",
            cutoff.date(),
            f"{dropped_by_date:,}",
            f"{len(df):,}",
        )
        if dropped_classes_by_date:
            logger.info("  Classes absent after %s: %s", cutoff.date(), dropped_classes_by_date)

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
            stats["dropped_retired_classes"] = retired_classes
            stats["dropped_retired_rows"] = dropped_retired
            logger.info(
                "Retired class filter (last seen before %s): dropped %s (%s rows)",
                active_cutoff.date(),
                retired_classes,
                f"{dropped_retired:,}",
            )
        else:
            logger.info(
                "Retired class filter (active since %s): no additional retired classes found",
                active_cutoff.date(),
            )

    if df.empty:
        raise ValueError("All training rows were removed by training_filter; relax filter settings.")

    df = df.reset_index(drop=True)
    stats["remaining_rows"] = len(df)
    stats["active_classes"] = int(df[TARGET_COL].nunique())
    logger.info(
        "Training records after filtering: %s / %s (%d active classes)",
        f"{len(df):,}",
        f"{initial_rows:,}",
        stats["active_classes"],
    )
    return df, stats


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
    logger: logging.Logger,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Combine enabled recency and tempered class weights into mean-1.0 sample weights."""
    recency_cfg = sw_cfg["recency"]
    class_cfg = sw_cfg["tempered_class_weight"]

    recency_enabled = bool(recency_cfg.get("enabled", False))
    class_enabled = bool(class_cfg.get("enabled", False))
    stats: dict[str, Any] = {
        "recency_enabled": recency_enabled,
        "tempered_class_weight_enabled": class_enabled,
    }

    if not recency_enabled and not class_enabled:
        logger.info("Sample weighting: disabled (uniform weights)")
        return None, stats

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
        stats["recency"] = {
            "half_life_years": float(recency_cfg["half_life_years"]),
            "min_weight": float(recency_cfg["min_weight"]),
            "gap_aware": bool(recency_cfg["gap_aware"]),
            "max_gap_days": int(recency_cfg["max_gap_days"]),
            "min": round(float(recency_w.min()), 6),
            "mean": round(float(recency_w.mean()), 6),
            "max": round(float(recency_w.max()), 6),
            "compressed_gaps": [
                {"start": str(s.date()), "end": str(e.date()), "days": d}
                for s, e, d in detected_gaps
            ],
        }
        logger.info(
            "Recency weighting enabled: half_life=%sy, min_weight=%s, gap_aware=%s (max_gap_days=%s)",
            recency_cfg["half_life_years"],
            recency_cfg["min_weight"],
            recency_cfg["gap_aware"],
            recency_cfg["max_gap_days"],
        )
        logger.info(
            "  Recency weight range: min=%.4f, mean=%.4f, max=%.4f",
            recency_w.min(),
            recency_w.mean(),
            recency_w.max(),
        )
        if detected_gaps:
            logger.info("  Compressed %d missing-data gap(s):", len(detected_gaps))
            for start_dt, end_dt, gap_days in detected_gaps:
                logger.info("    %s -> %s (%d days)", start_dt.date(), end_dt.date(), gap_days)

    if class_enabled:
        class_w, class_weight_map = compute_tempered_class_weights(
            y=y,
            alpha=float(class_cfg["alpha"]),
            max_weight=class_cfg.get("max_weight"),
        )
        weights *= class_w
        stats["tempered_class_weight"] = {
            "alpha": float(class_cfg["alpha"]),
            "max_weight": class_cfg.get("max_weight"),
            "class_weights": {str(cls): round(val, 6) for cls, val in sorted(class_weight_map.items())},
        }
        logger.info(
            "Tempered class weighting enabled: alpha=%s, max_weight=%s",
            class_cfg["alpha"],
            class_cfg.get("max_weight"),
        )
        for cls in sorted(class_weight_map):
            logger.info("  %-35s: %.4f", cls, class_weight_map[cls])

    weights /= weights.mean()
    stats["combined_weight_range"] = {
        "min": round(float(weights.min()), 6),
        "mean": round(float(weights.mean()), 6),
        "max": round(float(weights.max()), 6),
    }
    logger.info(
        "Combined normalized sample_weight: min=%.4f, mean=%.4f, max=%.4f",
        weights.min(),
        weights.mean(),
        weights.max(),
    )
    return weights, stats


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
    trace_dir: Path = DEFAULT_TRACE_DIR,
    log_every_iters: int = DEFAULT_LOG_EVERY_ITERS,
) -> None:
    """Load config from run_dir, filter/weight training data, train, evaluate, log, and save artifacts."""
    log_path = run_dir / LOG_FILENAME
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    trace_id = f"{run_dir.name}_{run_ts}"
    trace_path = trace_dir / f"{trace_id}.jsonl"

    logger = setup_logging(log_path)
    trace = TraceRecorder(trace_path=trace_path, run_name=run_dir.name, trace_id=trace_id, logger=logger)
    run_start_time = time.time()

    config_path = run_dir / CONFIG_FILENAME
    train_file = data_dir / "training.csv"
    validation_file = data_dir / "validation.csv"

    logger.info("Starting training run '%s' (trace_id=%s)", run_dir.name, trace_id)
    logger.info("Run directory:   %s", run_dir)
    logger.info("Config file:     %s", config_path)
    logger.info("Data directory:  %s", data_dir)
    logger.info("Training log:    %s", log_path)
    logger.info("Execution trace: %s", trace_path)

    trace.emit(
        "run_start",
        run_dir=str(run_dir),
        config_path=str(config_path),
        data_dir=str(data_dir),
        log_path=str(log_path),
        trace_path=str(trace_path),
        pid=os.getpid(),
        python_version=sys.version.split()[0],
    )

    try:
        # Step 1: Load and validate config.yaml
        with trace.step("load_config", 1) as step_details:
            config = load_config(config_path)
            filter_cfg = get_training_filter_config(config)
            sw_cfg = get_sample_weighting_config(config)
            step_details["training_filter"] = filter_cfg
            step_details["sample_weighting"] = sw_cfg
            logger.info("Loaded config.yaml successfully.")

        # Step 2: Load raw training data
        with trace.step("load_training_data", 2) as step_details:
            train = pd.read_csv(train_file, usecols=[DATE_COL, TEXT_COL, TARGET_COL])
            step_details["train_file"] = str(train_file)
            step_details["raw_training_records"] = len(train)
            logger.info("Raw training records: %s", f"{len(train):,}")

        # Step 3: Filter legacy dates and retired classes
        with trace.step("filter_training_data", 3) as step_details:
            train, filter_stats = filter_training_data(train, filter_cfg, logger)
            step_details.update(filter_stats)

        # Step 4: Load validation data
        with trace.step("load_validation_data", 4) as step_details:
            validation = pd.read_csv(validation_file, usecols=[TEXT_COL, TARGET_COL])
            step_details["validation_file"] = str(validation_file)
            step_details["validation_records"] = len(validation)
            logger.info("Validation records: %s", f"{len(validation):,}")

        X_train = train[TEXT_COL].astype(str)
        y_train = train[TARGET_COL]
        train_dates = train[DATE_COL]

        X_val = validation[TEXT_COL].astype(str)
        y_val = validation[TARGET_COL]

        # Step 5: Build ML pipeline from config
        with trace.step("build_pipeline", 5) as step_details:
            model = build_pipeline_from_config(config)
            feature_pipeline = model[:-1]
            classifier = model[-1]
            step_details["pipeline_steps"] = [
                {"name": name, "type": type(est).__name__} for name, est in model.steps
            ]
            logger.info("Pipeline:\n%s", model)

            if (
                sw_cfg["tempered_class_weight"].get("enabled")
                and getattr(classifier, "class_weight", None) is not None
            ):
                logger.warning(
                    "Both classifier.class_weight (%r) and tempered_class_weight are active; "
                    "consider setting class_weight: null in config.yaml to avoid double-weighting.",
                    classifier.class_weight,
                )

        # Step 6: Compute sample weights
        with trace.step("compute_sample_weights", 6) as step_details:
            sample_weights, sw_stats = compute_sample_weights(
                dates=train_dates,
                y=y_train,
                sw_cfg=sw_cfg,
                logger=logger,
            )
            step_details.update(sw_stats)

        # Step 7: Fit feature extraction pipeline (TF-IDF)
        training_start_time = time.time()
        with trace.step("fit_transform_features", 7) as step_details:
            X_train_transformed = feature_pipeline.fit_transform(X_train, y_train)
            step_details["feature_matrix_shape"] = list(X_train_transformed.shape)
            step_details["feature_matrix_dtype"] = str(X_train_transformed.dtype)
            if hasattr(X_train_transformed, "nnz"):
                step_details["feature_matrix_nnz"] = int(X_train_transformed.nnz)
            logger.info(
                "Feature matrix shape: %s, dtype: %s%s",
                X_train_transformed.shape,
                X_train_transformed.dtype,
                f", nnz: {X_train_transformed.nnz:,}" if hasattr(X_train_transformed, "nnz") else "",
            )

        # Step 8: Fit classifier with live per-iteration progress logging
        with trace.step("fit_classifier", 8) as step_details:
            solver_name = getattr(classifier, "solver", None)
            max_iter = int(getattr(classifier, "max_iter", DEFAULT_LOGREG_MAX_ITER))
            callback_attached = False

            if (
                _SklearnFitCallback is not None
                and solver_name == "lbfgs"
                and hasattr(classifier, "set_callbacks")
            ):
                progress_cb = LbfgsProgressCallback(
                    max_iter=max_iter,
                    log_every=log_every_iters,
                    logger=logger,
                    trace=trace,
                )
                classifier.set_callbacks(progress_cb)
                callback_attached = True
                logger.info(
                    "Attached live L-BFGS iteration logger (logging every %d iterations, max_iter=%d).",
                    log_every_iters,
                    max_iter,
                )

            try:
                with capture_solver_output(logger):
                    if sample_weights is not None:
                        classifier.fit(X_train_transformed, y_train, sample_weight=sample_weights)
                    else:
                        classifier.fit(X_train_transformed, y_train)
            finally:
                # Clear callback so no custom class is ever pickled into the saved .joblib model
                if callback_attached:
                    classifier.set_callbacks()

            training_time = time.time() - training_start_time
            step_details["solver"] = solver_name
            step_details["total_training_time_seconds"] = round(training_time, 4)
            step_details["classes"] = [str(c) for c in model.classes_]
            if hasattr(classifier, "n_iter_"):
                step_details["solver_iterations"] = classifier.n_iter_.tolist()
                logger.info("Solver finished after %s iterations.", classifier.n_iter_.tolist())
            logger.info("Total training time (features + classifier): %.2f minutes", training_time / 60.0)

        # Step 9: Validation inference and metrics
        with trace.step("evaluate_validation", 9) as step_details:
            t_inf = time.time()
            X_val_transformed = feature_pipeline.transform(X_val)
            y_pred = classifier.predict(X_val_transformed)
            inference_time = time.time() - t_inf
            logger.info("Validation transform + prediction completed in %.2fs", inference_time)

            accuracy = accuracy_score(y_val, y_pred)
            macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
            weighted_f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)

            train_probabilities = classifier.predict_proba(X_train_transformed)
            validation_probabilities = classifier.predict_proba(X_val_transformed)

            train_loss = log_loss(y_train, train_probabilities, labels=model.classes_)
            validation_loss = log_loss(y_val, validation_probabilities, labels=model.classes_)

            report = classification_report(
                y_val,
                y_pred,
                zero_division=0,
            )

            logger.info("=" * 60)
            logger.info("VALIDATION RESULTS")
            logger.info("=" * 60)
            logger.info("Accuracy:             %.4f", accuracy)
            logger.info("Macro F1:             %.4f", macro_f1)
            logger.info("Weighted F1:          %.4f", weighted_f1)
            logger.info("Training log loss:    %.4f", train_loss)
            logger.info("Validation log loss:  %.4f", validation_loss)
            logger.info("Validation pred time: %.2f seconds", inference_time)
            logger.info("Classification Report:\n%s", report)

            metrics_summary = {
                "accuracy": float(accuracy),
                "macro_f1": float(macro_f1),
                "weighted_f1": float(weighted_f1),
                "train_log_loss": float(train_loss),
                "validation_log_loss": float(validation_loss),
                "inference_time_seconds": round(inference_time, 4),
            }
            step_details.update(metrics_summary)
            trace.emit("metrics", **metrics_summary)

        # Step 10: Generate plots and save model and results.txt
        with trace.step("save_artifacts", 10) as step_details:
            saved_artifacts: list[dict[str, Any]] = []

            cm = confusion_matrix(y_val, y_pred, labels=model.classes_)
            display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)

            fig, ax = plt.subplots(figsize=(14, 12))
            display.plot(ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False)
            plt.title("Validation Confusion Matrix")
            plt.tight_layout()
            cm_path = run_dir / "validation_confusion_matrix.png"
            plt.savefig(cm_path, dpi=200)
            plt.close()
            saved_artifacts.append({"name": "confusion_matrix", "path": str(cm_path), "bytes": cm_path.stat().st_size})

            plt.figure(figsize=(8, 5))
            plt.bar(["Training", "Validation"], [train_loss, validation_loss])
            plt.ylabel("Log Loss")
            plt.title("Training vs Validation Log Loss")
            plt.tight_layout()
            loss_plot_path = run_dir / "training_validation_loss.png"
            plt.savefig(loss_plot_path, dpi=200)
            plt.close()
            saved_artifacts.append({"name": "loss_plot", "path": str(loss_plot_path), "bytes": loss_plot_path.stat().st_size})

            model_path = run_dir / model_filename
            joblib.dump(model, model_path)
            saved_artifacts.append({"name": "model", "path": str(model_path), "bytes": model_path.stat().st_size})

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
            saved_artifacts.append({"name": "results", "path": str(results_path), "bytes": results_path.stat().st_size})

            for artifact in saved_artifacts:
                trace.emit("artifact", **artifact)
            step_details["artifacts"] = saved_artifacts

            logger.info("Model saved to:   %s", model_path)
            logger.info("Results saved to: %s", results_path)
            logger.info("Plots saved to:   %s", run_dir)
            logger.info("Training log:     %s", log_path)
            logger.info("Trace archive:    %s", trace_path)

        total_elapsed = round(time.time() - run_start_time, 4)
        logger.info("Run '%s' finished successfully in %.2fs.", run_dir.name, total_elapsed)
        trace.emit(
            "run_end",
            status="ok",
            total_duration_seconds=total_elapsed,
            accuracy=float(accuracy),
            macro_f1=float(macro_f1),
            weighted_f1=float(weighted_f1),
        )
    except Exception as exc:
        total_elapsed = round(time.time() - run_start_time, 4)
        logger.exception("Run '%s' failed after %.2fs: %s", run_dir.name, total_elapsed, exc)
        trace.emit(
            "run_end",
            status="failed",
            total_duration_seconds=total_elapsed,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        raise
    finally:
        trace.close()
        for handler in list(logger.handlers):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + Logistic Regression model using config.yaml in a run folder."
    )
    parser.add_argument(
        "run_dir_pos",
        nargs="?",
        default=None,
        help="Run folder name (e.g. 'run-8') or path (e.g. 'environment/inputs/runs/run-8') containing config.yaml.",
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
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=DEFAULT_TRACE_DIR,
        help=f"Directory to store timestamped JSONL execution traces (default: {DEFAULT_TRACE_DIR})",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=DEFAULT_LOG_EVERY_ITERS,
        help=f"Log live L-BFGS solver progress every N iterations (default: {DEFAULT_LOG_EVERY_ITERS})",
    )
    args = parser.parse_args()

    run_dir_arg = args.run_dir_flag or args.run_dir_pos
    if not run_dir_arg:
        parser.error("Please specify a run folder containing config.yaml (e.g. 'run-8' or '--run-dir runs/run-8').")
    args.run_dir_arg = run_dir_arg
    return args


if __name__ == "__main__":
    args = parse_args()
    resolved_run_dir = resolve_run_dir(args.run_dir_arg)
    train_and_evaluate(
        run_dir=resolved_run_dir,
        data_dir=args.data_dir,
        model_filename=args.model_name,
        trace_dir=args.trace_dir,
        log_every_iters=args.log_every,
    )
