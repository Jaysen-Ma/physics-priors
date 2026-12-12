"""Unweighted log-frequency least squares for a normalised exponential.

Each positive-count rank contributes one squared log-frequency residual.
Callers supply operator counts or a matrix with one row per equation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physics_priors import RANDOM_SEED

BOUNDS = (0.0, 30.0)
BOUND_TOL = 1e-4
QUANTILE_METHOD = "linear"  # numpy.quantile, Hyndman-Fan type 7
BOOTSTRAP_SEED = RANDOM_SEED
BOOTSTRAP_REPS = 10000

STATUS_OK = "ok"
STATUS_BOUNDARY = "boundary"
STATUS_DEGENERATE = "degenerate"
STATUS_FAILED = "failed"


@dataclass
class ExponentialFit:
    beta: float | None
    status: str
    n_instances: int
    n_ranks: int


def positive_descending(counts) -> np.ndarray:
    """Positive counts sorted from most frequent to least frequent."""
    arr = np.asarray(list(counts.values()) if isinstance(counts, dict) else counts, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return arr
    return np.sort(arr)[::-1]


def log_rank_probabilities(beta: float, n_ranks: int) -> np.ndarray:
    """Log probabilities of ranks 1 through n_ranks under the exponential law."""
    rank = np.arange(1, n_ranks + 1, dtype=float)
    logp = -beta * rank
    logp -= np.logaddexp.reduce(logp)
    return logp


def _loss(beta: float, counts_desc: np.ndarray) -> float:
    logf = np.log(counts_desc / counts_desc.sum())
    resid = logf - log_rank_probabilities(beta, counts_desc.size)
    return float(resid @ resid)


def fit_ranked_counts(counts_desc: np.ndarray, *, xatol: float) -> tuple[float, str]:
    """Fit sorted, positive counts and return the estimate and fit status."""
    from scipy.optimize import minimize_scalar

    if counts_desc.size == 0:
        return float("nan"), STATUS_FAILED
    if counts_desc.size == 1:
        return float("nan"), STATUS_DEGENERATE
    try:
        fit = minimize_scalar(
            lambda beta: _loss(beta, counts_desc), bounds=BOUNDS,
            method="bounded", options={"xatol": xatol},
        )
    except (ValueError, RuntimeError):
        return float("nan"), STATUS_FAILED
    if not fit.success or not np.isfinite(fit.x):
        return float("nan"), STATUS_FAILED
    beta = float(fit.x)
    lower, upper = BOUNDS
    status = STATUS_BOUNDARY if beta <= lower + BOUND_TOL or beta >= upper - BOUND_TOL else STATUS_OK
    return beta, status


def fit_exponential(counts) -> ExponentialFit:
    """Fit beta by unweighted log-frequency least squares."""
    ranked = positive_descending(counts)
    beta, status = fit_ranked_counts(ranked, xatol=1e-10)
    return ExponentialFit(
        beta if np.isfinite(beta) else None, status,
        int(round(float(ranked.sum()))), int(ranked.size),
    )


def _weights(index: np.ndarray, n_rows: int) -> np.ndarray:
    return np.bincount(index, minlength=n_rows).astype(float)


def summarise_bootstrap(original: ExponentialFit, betas: np.ndarray, statuses: np.ndarray) -> dict:
    """Summarise bootstrap draws. Failed draws stay in ``betas`` as NaN.

    Percentile intervals and the standard error use the finite draws. If any
    draw failed or was degenerate, ``interval_validity`` is ``unresolved``:
    the interval is then only a summary of the successful draws.
    """
    betas = np.asarray(betas, dtype=float)
    statuses = np.asarray(statuses)
    finite = betas[np.isfinite(betas)]
    n_failed = int(np.sum(statuses == STATUS_FAILED))
    n_degenerate = int(np.sum(statuses == STATUS_DEGENERATE))
    n_boundary = int(np.sum(statuses == STATUS_BOUNDARY))
    n_ok = int(np.sum(statuses == STATUS_OK))
    unresolved = n_failed + n_degenerate > 0
    out = {
        "beta": original.beta,
        "status": original.status,
        "near_bound": original.status == STATUS_BOUNDARY,
        "n_instances": original.n_instances,
        "n_ranks": original.n_ranks,
        "n_boot": int(betas.size),
        "n_finite": int(finite.size),
        "n_ok": n_ok,
        "n_boundary": n_boundary,
        "n_degenerate": n_degenerate,
        "n_failed": n_failed,
        "interval_validity": "unresolved" if unresolved else "approximate_percentile",
        "quantile_method": QUANTILE_METHOD,
    }
    if finite.size == 0 or original.beta is None:
        out.update(boot_se=None, boot_bias=None, ci95=(None, None))
        return out
    se = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
    lo, hi = np.quantile(finite, [0.025, 0.975], method=QUANTILE_METHOD)
    out.update(
        boot_se=se,
        boot_bias=float(finite.mean() - original.beta),
        ci95=(float(lo), float(hi)),
    )
    return out


def bootstrap_type_matrix(
    matrix: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
    rng: np.random.Generator | None = None,
) -> tuple[ExponentialFit, np.ndarray, np.ndarray]:
    """Resample rows of a per-equation type-count matrix and refit.

    Each row is one equation. A bootstrap draw resamples rows with
    replacement. The original fit is computed on all rows. Returns
    ``(fit, betas, statuses)``.
    Status entries are the strings ``ok``, ``boundary``, ``degenerate`` and
    ``failed``. Non-numeric fits are NaN and are not deleted.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("matrix must have one row per equation")
    n_rows = matrix.shape[0]
    original = fit_exponential(matrix.sum(axis=0))
    betas = np.full(n_boot, np.nan)
    statuses = np.empty(n_boot, dtype=object)
    if n_rows == 0:
        statuses[:] = STATUS_FAILED
        return original, betas, statuses
    generator = rng if rng is not None else np.random.default_rng(seed)
    for i in range(n_boot):
        drawn = generator.integers(0, n_rows, n_rows)
        ranks = positive_descending(_weights(drawn, n_rows) @ matrix)
        beta, status = fit_ranked_counts(ranks, xatol=1e-8)
        betas[i] = beta
        statuses[i] = status
    return original, betas, statuses
