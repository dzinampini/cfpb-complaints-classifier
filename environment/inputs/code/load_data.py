"""Data loading, temporal/retired-class filtering, and sample weighting utilities.

Handles loading processed CFPB complaint splits (`training.csv`, `validation.csv`,
and `testing.csv`), leak-free pre-2018 / retired-class filtering, gap-aware
recency weighting (compressing long missing-data outages such as 2023-09 to
2024-10), and tempered inverse-frequency class weighting.
"""

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data" / "processed"
DEFAULT_RAW_FILE = ROOT / "data" / "raw" / "complaints_model_ready.csv"

DATE_COL = "Date received"
TEXT_COL = "Consumer complaint narrative"
TARGET_COL = "Normalised_Product"

SPLIT_FILENAMES = {
    "train": "training.csv",
    "training": "training.csv",
    "val": "validation.csv",
    "validation": "validation.csv",
    "test": "testing.csv",
    "testing": "testing.csv",
}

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


def get_split_path(split: str, data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Return the CSV path for 'training', 'validation', or 'testing'."""
    key = split.lower()
    if key not in SPLIT_FILENAMES:
        valid = ", ".join(sorted({"training", "validation", "testing"}))
        raise ValueError(f"Unknown split '{split}'. Expected one of: {valid}")
    return Path(data_dir) / SPLIT_FILENAMES[key]


def load_split(
    split: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    include_date: bool = False,
) -> pd.DataFrame:
    """Load a processed split CSV with only the columns needed for modeling."""
    path = get_split_path(split, data_dir=data_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"Processed split file not found: {path}. Run code/split_data.py first."
        )
    usecols = [DATE_COL, TEXT_COL, TARGET_COL] if include_date else [TEXT_COL, TARGET_COL]
    return pd.read_csv(path, usecols=usecols)


def load_training_data(data_dir: Path = DEFAULT_DATA_DIR, include_date: bool = True) -> pd.DataFrame:
    """Load processed training.csv."""
    return load_split("training", data_dir=data_dir, include_date=include_date)


def load_validation_data(data_dir: Path = DEFAULT_DATA_DIR, include_date: bool = False) -> pd.DataFrame:
    """Load processed validation.csv."""
    return load_split("validation", data_dir=data_dir, include_date=include_date)


def load_testing_data(data_dir: Path = DEFAULT_DATA_DIR, include_date: bool = False) -> pd.DataFrame:
    """Load processed held-out testing.csv."""
    return load_split("testing", data_dir=data_dir, include_date=include_date)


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
    logger: logging.Logger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter legacy pre-cutoff records and retired classes using training dates only."""
    log = logger or logging.getLogger(__name__)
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
        log.info(
            "Training date filter (>= %s): dropped %s legacy rows (%s remaining)",
            cutoff.date(),
            f"{dropped_by_date:,}",
            f"{len(df):,}",
        )
        if dropped_classes_by_date:
            log.info("  Classes absent after %s: %s", cutoff.date(), dropped_classes_by_date)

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
            log.info(
                "Retired class filter (last seen before %s): dropped %s (%s rows)",
                active_cutoff.date(),
                retired_classes,
                f"{dropped_retired:,}",
            )
        else:
            log.info(
                "Retired class filter (active since %s): no additional retired classes found",
                active_cutoff.date(),
            )

    if df.empty:
        raise ValueError("All training rows were removed by training_filter; relax filter settings.")

    df = df.reset_index(drop=True)
    stats["remaining_rows"] = len(df)
    stats["active_classes"] = int(df[TARGET_COL].nunique())
    log.info(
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
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Combine enabled recency and tempered class weights into mean-1.0 sample weights."""
    log = logger or logging.getLogger(__name__)
    recency_cfg = sw_cfg["recency"]
    class_cfg = sw_cfg["tempered_class_weight"]

    recency_enabled = bool(recency_cfg.get("enabled", False))
    class_enabled = bool(class_cfg.get("enabled", False))
    stats: dict[str, Any] = {
        "recency_enabled": recency_enabled,
        "tempered_class_weight_enabled": class_enabled,
    }

    if not recency_enabled and not class_enabled:
        log.info("Sample weighting: disabled (uniform weights)")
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
        log.info(
            "Recency weighting enabled: half_life=%sy, min_weight=%s, gap_aware=%s (max_gap_days=%s)",
            recency_cfg["half_life_years"],
            recency_cfg["min_weight"],
            recency_cfg["gap_aware"],
            recency_cfg["max_gap_days"],
        )
        log.info(
            "  Recency weight range: min=%.4f, mean=%.4f, max=%.4f",
            recency_w.min(),
            recency_w.mean(),
            recency_w.max(),
        )
        if detected_gaps:
            log.info("  Compressed %d missing-data gap(s):", len(detected_gaps))
            for start_dt, end_dt, gap_days in detected_gaps:
                log.info("    %s -> %s (%d days)", start_dt.date(), end_dt.date(), gap_days)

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
        log.info(
            "Tempered class weighting enabled: alpha=%s, max_weight=%s",
            class_cfg["alpha"],
            class_cfg.get("max_weight"),
        )
        for cls in sorted(class_weight_map):
            log.info("  %-35s: %.4f", cls, class_weight_map[cls])

    weights /= weights.mean()
    stats["combined_weight_range"] = {
        "min": round(float(weights.min()), 6),
        "mean": round(float(weights.mean()), 6),
        "max": round(float(weights.max()), 6),
    }
    log.info(
        "Combined normalized sample_weight: min=%.4f, mean=%.4f, max=%.4f",
        weights.min(),
        weights.mean(),
        weights.max(),
    )
    return weights, stats


def duplicate_row_groups(texts: pd.Series, y: pd.Series) -> np.ndarray:
    """Group id per row for exact duplicate (narrative, label) pairs.

    Ids are assigned in order of first appearance, so the first row of every group is in
    ascending row order. Cheap to compute while the raw texts are still in memory (before
    the memory-heavy TF-IDF / solver steps).
    """
    text_codes = pd.factorize(texts, sort=False)[0].astype(np.int64)
    label_codes = pd.factorize(y, sort=False)[0].astype(np.int64)
    n_labels = int(label_codes.max()) + 1 if len(label_codes) else 1
    inverse = pd.factorize(text_codes * n_labels + label_codes, sort=False)[0]
    return inverse.astype(np.int64)


def aggregate_duplicate_rows(
    X,
    inverse: np.ndarray,
    y: pd.Series,
    sample_weight: np.ndarray | None,
) -> tuple[Any, pd.Series, np.ndarray, dict[str, Any]]:
    """Collapse exact duplicate (narrative, label) training rows into one weighted row.

    Identical narratives produce identical TF-IDF rows, so for a sample-weighted loss
    ``sum_i w_i * L(x_i, y_i)`` merging k identical (x, y) rows into one row with weight
    ``w_1 + ... + w_k`` leaves the objective, its gradient, ``sum(sample_weight)`` (which
    scales the L2 penalty) and therefore the fitted model mathematically unchanged, while
    every L-BFGS iteration touches fewer rows. TF-IDF is fitted *before* this step on all
    rows, so vocabulary and idf are unaffected.

    ``inverse`` comes from :func:`duplicate_row_groups` and maps every original row to
    its unique row (use it to expand per-row outputs back). The CSR rows are compacted one
    array at a time to keep peak memory low; ``X`` must not be used by the caller
    afterwards.

    Returns (X_unique, y_unique, weight_unique, stats).
    """
    import scipy.sparse as sp

    n_rows = X.shape[0]
    n_unique = int(inverse.max()) + 1
    first_idx = np.full(n_unique, n_rows, dtype=np.int64)
    np.minimum.at(first_idx, inverse, np.arange(n_rows, dtype=np.int64))

    base_weight = np.ones(n_rows) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    weight_unique = np.bincount(inverse, weights=base_weight, minlength=n_unique)

    keep_rows = np.zeros(n_rows, dtype=bool)
    keep_rows[first_idx] = True
    row_nnz = np.diff(X.indptr)
    keep_nnz = np.repeat(keep_rows, row_nnz)
    new_indptr = np.zeros(n_unique + 1, dtype=X.indptr.dtype)
    np.cumsum(row_nnz[first_idx], out=new_indptr[1:])
    data = X.data[keep_nnz]
    X.data = data  # release the original values before copying indices
    indices = X.indices[keep_nnz]
    X.indices = indices
    del keep_nnz

    X_unique = sp.csr_matrix((data, indices, new_indptr), shape=(n_unique, X.shape[1]), copy=False)
    y_unique = y.iloc[first_idx].reset_index(drop=True)
    stats = {
        "rows_before_dedup": int(n_rows),
        "rows_after_dedup": int(n_unique),
        "duplicate_rows_merged": int(n_rows - n_unique),
        "nnz_after_dedup": int(X_unique.nnz),
    }
    return X_unique, y_unique, weight_unique, stats


def inspect_splits(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Print row counts, date ranges, and class counts across training, validation, and testing splits."""
    for split in ("training", "validation", "testing"):
        path = get_split_path(split, data_dir=data_dir)
        if not path.is_file():
            print(f"{split:10s}: MISSING ({path})")
            continue
        df = pd.read_csv(path, usecols=[DATE_COL, TARGET_COL])
        dates = pd.to_datetime(df[DATE_COL], errors="coerce")
        print(
            f"{split:10s}: {len(df):>9,} rows | "
            f"{dates.min().date()} -> {dates.max().date()} | "
            f"{df[TARGET_COL].nunique()} classes | {path.name}"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect processed training/validation/testing splits.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory containing processed CSV splits (default: {DEFAULT_DATA_DIR})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    inspect_splits(data_dir=args.data_dir)
