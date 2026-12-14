"""Multi-threaded loss/gradient for scikit-learn's multinomial L-BFGS LogisticRegression.

Why this exists
---------------
``LogisticRegression(solver="lbfgs")`` spends almost all of its time in
``LinearModelLoss.loss_gradient``, which performs two single-threaded scipy sparse
products per function evaluation on the (n_samples x n_features) TF-IDF matrix:

* forward:  ``raw = X @ W.T + b``            (n_samples x n_classes)
* backward: ``grad = G.T @ X``               (n_classes x n_features)

scikit-learn hard-codes ``n_threads = 1`` for this path and scipy's sparse kernels are
single-threaded, so on a 1.4M x 200k matrix with ~280M non-zeros each L-BFGS iteration
uses one core. scipy's sparse kernels *do* release the GIL, so the same work can be split
over row blocks and run on a thread pool with no extra copies of the matrix.

What is (and is not) changed
----------------------------
The objective, the optimizer (scipy L-BFGS-B with sklearn's exact options), the
iteration count, tolerances, sample weights and regularization are untouched; only the
evaluation of ``loss_gradient`` is parallelized:

* raw predictions, point-wise losses/gradients, the loss value and the intercept
  gradient are bit-for-bit identical to scikit-learn's serial implementation
  (same dtypes, each row computed by the same scipy/Cython kernel, and the final
  reductions done over the full arrays exactly as scikit-learn does);
* the coefficient gradient is the sum of per-block partial products, which only
  changes floating-point summation order (float32 rounding level, ~1e-7 relative);
* the row-block partition and the reduction order are fixed, so results are
  deterministic for a given ``n_threads``.

The patch is installed only inside the ``threaded_loss_gradient`` context manager
(around ``classifier.fit``) and restored afterwards, so the fitted/pickled model is a
plain scikit-learn ``LogisticRegression`` with zero custom dependencies.
"""

from __future__ import annotations

import contextlib
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import _linear_loss


_ORIGINAL_LOSS_GRADIENT = _linear_loss.LinearModelLoss.loss_gradient

# Row blocks handed to the thread pool; several per thread so dynamic scheduling can
# balance heterogeneous cores (e.g. Apple performance/efficiency cores).
DEFAULT_BLOCKS_PER_THREAD = 4


def default_n_threads() -> int:
    """Use every available core by default (override with --n-threads / N_THREADS env)."""
    env = os.environ.get("N_THREADS")
    if env:
        return max(1, int(env))
    return max(1, os.cpu_count() or 1)


def _row_bounds(indptr: np.ndarray, n_parts: int) -> np.ndarray:
    """Split rows into n_parts contiguous ranges with roughly equal non-zeros."""
    n_rows = indptr.shape[0] - 1
    targets = np.linspace(0, indptr[-1], n_parts + 1)
    bounds = np.searchsorted(indptr, targets, side="left").astype(np.int64)
    bounds[0], bounds[-1] = 0, n_rows
    return np.unique(bounds)


def _csr_rows(X: sp.csr_matrix, start: int, stop: int) -> sp.csr_matrix:
    """Zero-copy CSR view of rows [start, stop) (shares data/indices with X)."""
    lo, hi = X.indptr[start], X.indptr[stop]
    return sp.csr_matrix(
        (X.data[lo:hi], X.indices[lo:hi], X.indptr[start : stop + 1] - lo),
        shape=(stop - start, X.shape[1]),
        copy=False,
    )


class _BlockPlan:
    """Precomputed zero-copy row blocks of a CSR matrix."""

    def __init__(self, X: sp.csr_matrix, n_threads: int) -> None:
        self.key = (id(X), X.shape, X.nnz, X.data.ctypes.data)
        n_blocks = max(1, n_threads * DEFAULT_BLOCKS_PER_THREAD)
        bounds = _row_bounds(X.indptr, n_blocks)
        self.blocks: list[tuple[int, int, sp.csr_matrix]] = [
            (int(a), int(b), _csr_rows(X, int(a), int(b))) for a, b in zip(bounds[:-1], bounds[1:])
        ]


class _ThreadedLossGradient:
    def __init__(self, n_threads: int) -> None:
        self.n_threads = n_threads
        self.pool = ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="lbfgs-grad")
        self.plan: _BlockPlan | None = None

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        self.plan = None

    def _get_plan(self, X: sp.csr_matrix) -> _BlockPlan:
        key = (id(X), X.shape, X.nnz, X.data.ctypes.data)
        if self.plan is None or self.plan.key != key:
            self.plan = _BlockPlan(X, self.n_threads)
        return self.plan

    def supports(self, loss_obj, X, raw_prediction, l1_reg_strength) -> bool:
        return (
            self.n_threads > 1
            and raw_prediction is None
            and not l1_reg_strength
            and loss_obj.base_loss.is_multiclass
            and sp.issparse(X)
            and X.format == "csr"
            and isinstance(X.data, np.ndarray)
        )

    def __call__(
        self,
        loss_obj,
        coef,
        X,
        y,
        sample_weight=None,
        l1_reg_strength=0.0,
        l2_reg_strength=0.0,
        n_threads=1,
        raw_prediction=None,
    ):
        if not self.supports(loss_obj, X, raw_prediction, l1_reg_strength):
            return _ORIGINAL_LOSS_GRADIENT(
                loss_obj, coef, X, y, sample_weight, l1_reg_strength,
                l2_reg_strength, n_threads, raw_prediction,
            )

        (n_samples, n_features), n_classes = X.shape, loss_obj.base_loss.n_classes
        n_dof = n_features + int(loss_obj.fit_intercept)
        weights, intercept = loss_obj.weight_intercept(coef)
        # Same casts as LinearModelLoss.weight_intercept_raw: the products run in X.dtype
        # (float32 for this project's TF-IDF matrix).
        weights_x = np.asarray(weights, dtype=X.dtype)
        intercept_x = np.asarray(intercept, dtype=X.dtype)
        weights_x_T = weights_x.T
        sw_sum = n_samples if sample_weight is None else np.sum(sample_weight)

        # Full-length outputs so the final reductions match scikit-learn exactly.
        loss_full = np.empty_like(y)
        grad_pointwise = np.empty((n_samples, n_classes), dtype=X.dtype)
        plan = self._get_plan(X)

        def run_block(block) -> np.ndarray:
            a, b, Xb = block
            raw = Xb @ weights_x_T + intercept_x  # rows a:b of X @ W.T + b
            loss_obj.base_loss.loss_gradient(
                y_true=y[a:b],
                raw_prediction=raw,
                sample_weight=None if sample_weight is None else sample_weight[a:b],
                loss_out=loss_full[a:b],
                gradient_out=grad_pointwise[a:b],
                n_threads=1,
            )
            gp = grad_pointwise[a:b]
            gp /= sw_sum
            return Xb.T @ gp  # partial (n_features, n_classes) of G.T @ X

        grad_X_T = None
        # executor.map yields in submission order -> fixed, deterministic reduction order.
        for partial in self.pool.map(run_block, plan.blocks):
            if grad_X_T is None:
                grad_X_T = partial
            else:
                grad_X_T += partial

        loss = float(np.sum(loss_full) / sw_sum)
        if l2_reg_strength > 0:
            loss += loss_obj.l2_penalty(weights, l2_reg_strength)

        grad = np.empty((n_classes, n_dof), dtype=weights.dtype, order="F")
        grad[:, :n_features] = grad_X_T.T + l2_reg_strength * weights
        if loss_obj.fit_intercept:
            grad[:, -1] = np.sum(grad_pointwise, axis=0)
        if coef.ndim == 1:
            grad = grad.ravel(order="F")
        return loss, grad


@contextlib.contextmanager
def threaded_loss_gradient(n_threads: int | None = None) -> Iterator[int]:
    """Temporarily parallelize LinearModelLoss.loss_gradient for sparse multinomial fits."""
    n = default_n_threads() if n_threads is None else max(1, int(n_threads))
    impl = _ThreadedLossGradient(n)

    def patched(self, coef, X, y, sample_weight=None, l1_reg_strength=0.0,
                l2_reg_strength=0.0, n_threads=1, raw_prediction=None):
        return impl(self, coef, X, y, sample_weight, l1_reg_strength,
                    l2_reg_strength, n_threads, raw_prediction)

    _linear_loss.LinearModelLoss.loss_gradient = patched
    try:
        yield n
    finally:
        _linear_loss.LinearModelLoss.loss_gradient = _ORIGINAL_LOSS_GRADIENT
        impl.close()
