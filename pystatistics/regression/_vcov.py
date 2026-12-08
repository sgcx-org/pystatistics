"""Coefficient covariance (``vcov``) for linear models and GLMs.

Both models share the form ``scale * (X'WX)^{-1}``: ``scale`` is sigma^2 =
RSS/df for a linear model and the dispersion for a GLM; ``W`` is the prior
weights (linear model) or the final IRLS working weights (GLM). On the CPU
path the inverse comes from the pivoted QR factor of ``sqrt(W) X`` the fit
already holds, ``(X'WX)^{-1} = P R^{-1} R^{-T} P'``, which is what R's
``summary.lm`` / ``summary.glm`` (and hence ``vcov``) use. GPU backends keep
no QR factor; there the inverse is taken of a float64 Gram matrix.

The covariance is defined only for a full-rank, unpenalized fit. Anything
else raises: an aliased coefficient has no variance, and a ridge fit is a
biased estimator whose ``(X'WX)^{-1}`` covariance would be misleading.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_triangular

from pystatistics.core.exceptions import SingularMatrixError, ValidationError


def check_vcov_defined(
    *,
    penalized: bool,
    rank: int | None,
    pivot: Any,
    names: tuple[str, ...],
    model: str,
) -> None:
    """Raise unless the fit has a well-defined coefficient covariance.

    ``rank`` is the pivoted-QR rank of a CPU fit. Pass None for a GPU fit: its
    rank is a float32 estimate that flags designs which are ill-conditioned
    but full rank in float64, so rank is judged instead from the float64 Gram
    matrix in :func:`vcov_from_gram`.
    """
    p = len(names)
    if penalized:
        raise ValidationError(
            f"vcov is not defined for a penalized (ridge) {model}: the "
            "(X'WX)^{-1} covariance does not apply to a biased estimator. "
            "Refit without l2= for inference."
        )
    if rank is not None and rank < p:
        aliased = ()
        if pivot is not None:
            aliased = tuple(names[i] for i in np.asarray(pivot)[rank:])
        which = f": aliased {', '.join(aliased)}" if aliased else ""
        raise SingularMatrixError(
            f"vcov is not defined for a rank-deficient {model} (rank {rank} "
            f"< {p} coefficients{which}). Drop the aliased columns and refit.",
            matrix_name="X'WX",
            rank=rank,
            expected_rank=p,
        )


def vcov_from_qr(
    R: NDArray[np.floating[Any]],
    pivot: Any,
    scale: float,
) -> NDArray[np.floating[Any]]:
    """``scale * (X'WX)^{-1}`` from a full-rank pivoted QR factor, original order."""
    pivot = np.asarray(pivot)
    p = len(pivot)
    R_inv = solve_triangular(R[:p, :p], np.eye(p), lower=False)
    cov_pivoted = R_inv @ R_inv.T
    cov = np.empty((p, p), dtype=np.float64)
    cov[np.ix_(pivot, pivot)] = cov_pivoted
    return _finish(scale * cov)


def vcov_from_gram(
    gram: NDArray[np.floating[Any]],
    scale: float,
) -> NDArray[np.floating[Any]]:
    """``scale * gram^{-1}`` for a float64 Gram matrix ``X'WX``.

    Raises if the Gram is numerically rank deficient in float64: an
    eigenvalue below ``p * eps * max eigenvalue`` (the accuracy to which the
    Gram's eigenvalues are known).
    """
    gram = np.asarray(gram, dtype=np.float64)
    p = gram.shape[0]
    eig = np.linalg.eigvalsh(0.5 * (gram + gram.T))
    tol = p * np.finfo(np.float64).eps * max(float(eig[-1]), 0.0)
    rank = int(np.sum(eig > tol))
    if rank < p:
        raise SingularMatrixError(
            f"vcov is not defined: X'WX is numerically rank deficient in "
            f"float64 (rank {rank} < {p}).",
            matrix_name="X'WX", rank=rank, expected_rank=p,
        )
    try:
        inv = np.linalg.inv(gram)
    except np.linalg.LinAlgError as exc:
        raise SingularMatrixError(
            "vcov is not defined: X'WX is singular.", matrix_name="X'WX",
        ) from exc
    return _finish(scale * inv)


def rank_deficient_standard_errors(
    R: NDArray[np.floating[Any]],
    pivot: Any,
    rank: int,
    scale: float,
) -> NDArray[np.floating[Any]]:
    """SEs of a rank-deficient pivoted-QR fit: NaN for the aliased
    coefficients, ``sqrt(scale * diag((X_1'WX_1)^{-1}))`` for the estimable
    ones (as R's ``summary.lm`` / ``summary.glm`` report them)."""
    pivot = np.asarray(pivot)
    se = np.full(len(pivot), np.nan, dtype=np.float64)
    try:
        R_inv = solve_triangular(R[:rank, :rank], np.eye(rank), lower=False)
    except np.linalg.LinAlgError:
        return se
    se[pivot[:rank]] = np.sqrt(scale * np.sum(R_inv ** 2, axis=1))
    return se


def _finish(cov: NDArray[np.floating[Any]]) -> NDArray[np.floating[Any]]:
    """Symmetrize and refuse a covariance that is not usable."""
    cov = 0.5 * (cov + cov.T)
    d = np.diag(cov)
    if not (np.all(np.isfinite(cov)) and np.all(d > 0)):
        raise SingularMatrixError(
            "vcov is not defined: the inverse of X'WX is not finite and "
            "positive on the diagonal (numerically singular design).",
            matrix_name="X'WX",
        )
    return cov
