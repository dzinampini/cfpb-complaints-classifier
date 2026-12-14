"""TF-IDF text-to-numerical feature extraction module.
"""

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer


DTYPE_REGISTRY = {
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
}

FLOAT_PARAM_NAMES = {"max_df"}

REDACTION_FREE_TOKEN_PATTERN = r"(?u)\b(?![xX]{2,}\b)\w\w+\b"
DEFAULT_CLEAN_REDACTIONS = True
DEFAULT_TFIDF_MIN_DF = 3


def normalize_tfidf_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert YAML-loaded TfidfVectorizer parameters into sklearn-compatible Python types."""
    normalized = dict(params)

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

    analyzer = normalized.get("analyzer", "word")
    clean_redactions = normalized.pop("clean_redactions", DEFAULT_CLEAN_REDACTIONS)
    if clean_redactions and analyzer == "word" and "token_pattern" not in normalized:
        normalized["token_pattern"] = REDACTION_FREE_TOKEN_PATTERN

    normalized.setdefault("min_df", DEFAULT_TFIDF_MIN_DF)

    for key in FLOAT_PARAM_NAMES:
        if key in normalized and isinstance(normalized[key], str):
            try:
                normalized[key] = float(normalized[key])
            except ValueError:
                pass

    return normalized


def build_tfidf_vectorizer(params: dict[str, Any]) -> TfidfVectorizer:
    """Instantiate a configured TfidfVectorizer from YAML step parameters."""
    return TfidfVectorizer(**normalize_tfidf_params(params))


def build_tfidf_from_config(config: dict[str, Any]) -> tuple[str, TfidfVectorizer]:
    """Extract and instantiate the TfidfVectorizer step from a full run config dict."""
    steps = config.get("model", {}).get("steps") or []
    for step in steps:
        if step.get("type") == "TfidfVectorizer":
            step_name = step.get("name", "tfidf")
            return step_name, build_tfidf_vectorizer(step.get("parameters") or {})
    raise ValueError("No 'TfidfVectorizer' step found in config['model']['steps'].")


def fit_transform_features(
    vectorizer: TfidfVectorizer,
    texts: pd.Series | list[str],
    y: pd.Series | None = None,
) -> spmatrix:
    """Fit the TF-IDF vectorizer on training texts and return the sparse feature matrix."""
    return vectorizer.fit_transform(texts, y)


def transform_features(
    vectorizer: TfidfVectorizer,
    texts: pd.Series | list[str],
) -> spmatrix:
    """Transform validation/test/inference texts using a fitted TF-IDF vectorizer."""
    return vectorizer.transform(texts)
