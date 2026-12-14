"""TF-IDF text-to-numerical feature extraction module.
"""

import os
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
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

# Parallel transform settings: below this many documents process start-up costs more
# than it saves; several chunks per worker lets fast cores pick up extra work.
PARALLEL_TRANSFORM_MIN_DOCS = 20_000
PARALLEL_CHUNKS_PER_JOB = 2


def default_n_jobs() -> int:
    """Worker processes for TF-IDF transforms (override with the N_JOBS env variable)."""
    env = os.environ.get("N_JOBS")
    if env:
        return max(1, int(env))
    return max(1, os.cpu_count() or 1)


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
    n_jobs: int | None = None,
) -> spmatrix:
    """Transform validation/test/inference texts using a fitted TF-IDF vectorizer.

    Tokenization is pure Python (GIL-bound), so large inputs are split into contiguous
    chunks transformed in parallel worker processes and stacked back in order. Every
    document is transformed independently (fixed vocabulary + idf, per-row L2 norm), so
    the stacked matrix is identical to a single ``vectorizer.transform(texts)`` call.
    """
    n_jobs = default_n_jobs() if n_jobs is None else max(1, int(n_jobs))
    n_docs = len(texts)
    if n_jobs <= 1 or n_docs < PARALLEL_TRANSFORM_MIN_DOCS:
        return vectorizer.transform(texts)

    if isinstance(texts, pd.Series):
        texts = texts.tolist()
    n_chunks = min(n_docs, n_jobs * PARALLEL_CHUNKS_PER_JOB)
    bounds = np.linspace(0, n_docs, n_chunks + 1).astype(int)
    parts = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(vectorizer.transform)(texts[a:b]) for a, b in zip(bounds[:-1], bounds[1:])
    )
    return sp.vstack(parts, format="csr")
