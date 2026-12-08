"""
Observed information matrix of the incomplete-data multivariate normal model.

Parameter vector
----------------
theta = [mu (p) ; vech(Sigma) (p(p+1)/2)], where vech lists the lower triangle
row by row: (0,0), (1,0), (1,1), (2,0), (2,1), (2,2), ... — the order of
``np.tril_indices(p)``. Each covariance entry appears once (sigma_ij for i >= j).

What is computed
----------------
The observed information J(theta) = -d^2 loglik / d theta d theta^T of the
observed-data log-likelihood, evaluated exactly (analytic second derivatives,
float64, no finite differences). Under missing at random the observed
information, not the expected information, is the valid basis for standard
errors (Kenward and Molenberghs, 1998): the expected information computed as if
the missingness were MCAR ignores the dependence of the missingness on the
observed values.

Derivation (per missingness pattern k)
--------------------------------------
Let O be the observed coordinates, S = Sigma_O^{-1}, delta = ybar_k - mu_O,
M = C_k + n_k delta delta^T (C_k the centered scatter), T = S M S. For
symmetric directions A, B of Sigma and u of mu, the pattern's log-likelihood
loglik_k = -(1/2)(n_k log|Sigma_O| + tr(S M)) + const has

    d^2 loglik_k [u, u']  = -n_k u^T S u'
    d^2 loglik_k [u, B]   = -n_k u^T S B S delta
    d^2 loglik_k [A, B]   = (n_k / 2) tr(S A S B) - tr(T A S B)   (symmetrized)

For the vech coordinate a = (i, j) the direction is A = e_i e_j^T + e_j e_i^T
(i != j) or e_i e_i^T (i == j), so tr(X A Y B) for symmetric X, Y reduces to
four products of entries of X and Y (``_trace_pairs``). Patterns are summed;
each touches only the parameters of its observed coordinates.

Cost: sum over patterns of (v_k(v_k+1)/2)^2 floating-point products, where v_k
is the number of observed coordinates of pattern k. It is computed on demand
(the solution object caches it), never during fitting.

Contract: ``data`` is (n, p) with NaN for missing values and no all-NaN rows;
``mu`` (p,) and ``sigma`` (p, p) are the estimates, with sigma symmetric
positive definite on every pattern's observed block. Violations raise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pystatistics.core.exceptions import NumericalError, ValidationError
from pystatistics.mvnmle._objectives._pattern_grouping import group_rows_by_pattern


def vech_index(p: int) -> NDArray[np.int64]:
    """Map (i, j), i >= j, to its position in vech: ``idx[i, j]``.

    Entries above the diagonal mirror their transpose, so ``idx[j, i]`` is the
    same position. Positions are counted from 0 within the vech block.
    """
    rows, cols = np.tril_indices(p)
    idx = np.empty((p, p), dtype=np.int64)
    idx[rows, cols] = np.arange(rows.size)
    idx[cols, rows] = np.arange(rows.size)
    return idx


def parameter_labels(names: tuple[str, ...]) -> tuple[str, ...]:
    """Labels for theta: ``mean[a]``, then ``var[a]`` / ``cov[a,b]`` in vech order."""
    p = len(names)
    labels = [f"mean[{nm}]" for nm in names]
    rows, cols = np.tril_indices(p)
    for i, j in zip(rows.tolist(), cols.tolist()):
        if i == j:
            labels.append(f"var[{names[i]}]")
        else:
            labels.append(f"cov[{names[i]},{names[j]}]")
    return tuple(labels)


def _trace_pairs(
    x: NDArray[np.float64], y: NDArray[np.float64],
    ii: NDArray[np.int64], jj: NDArray[np.int64], half: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``F[a, b] = tr(X A_a Y B_b)`` over the local vech directions.

    ``ii``, ``jj`` are the local (row, column) indices of each vech direction
    and ``half`` is 0.5 on the diagonal (where the four-term sum double
    counts) and 1 elsewhere. X and Y must be symmetric.
    """
    f = (x[np.ix_(ii, jj)] * y[np.ix_(jj, ii)]
         + x[np.ix_(ii, ii)] * y[np.ix_(jj, jj)]
         + x[np.ix_(jj, jj)] * y[np.ix_(ii, ii)]
         + x[np.ix_(jj, ii)] * y[np.ix_(ii, jj)])
    return f * np.outer(half, half)


def observed_information(
    data: NDArray[np.floating[Any]],
    mu: NDArray[np.floating[Any]],
    sigma: NDArray[np.floating[Any]],
) -> NDArray[np.float64]:
    """Observed information J = -Hessian of the observed-data log-likelihood.

    Returns a symmetric (p + p(p+1)/2) square matrix in the theta order of the
    module docstring. Raises ``ValidationError`` on inconsistent shapes and
    ``NumericalError`` if a pattern's covariance block is not positive definite.
    """
    data = np.asarray(data, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    if data.ndim != 2:
        raise ValidationError(f"data must be 2D, got {data.ndim}D")
    p = data.shape[1]
    if mu.shape != (p,) or sigma.shape != (p, p):
        raise ValidationError(
            f"mu {mu.shape} and sigma {sigma.shape} do not match p={p}"
        )

    q = p * (p + 1) // 2
    vidx = vech_index(p)
    hessian = np.zeros((p + q, p + q))

    for group in group_rows_by_pattern(data):
        obs = group.observed_indices
        v = obs.size
        n_k = float(group.n_obs)
        try:
            chol = np.linalg.cholesky(sigma[np.ix_(obs, obs)])
        except np.linalg.LinAlgError as exc:
            raise NumericalError(
                "The fitted covariance is not positive definite on the observed "
                f"variables {obs.tolist()} of a missingness pattern, so the "
                "observed information cannot be formed."
            ) from exc
        chol_inv = np.linalg.inv(chol)
        s = chol_inv.T @ chol_inv

        ybar = group.data.mean(axis=0)
        centered = group.data - ybar
        delta = ybar - mu[obs]
        m = centered.T @ centered + n_k * np.outer(delta, delta)
        t = s @ m @ s
        w = s @ delta

        ii, jj = np.tril_indices(v)
        half = np.where(ii == jj, 0.5, 1.0)
        mean_pos = obs
        cov_pos = p + vidx[obs[ii], obs[jj]]

        # mean-mean block
        hessian[np.ix_(mean_pos, mean_pos)] += -n_k * s
        # mean-covariance block: -n_k * u^T S B S delta for B = vech direction
        cross = -n_k * half * (s[:, ii] * w[jj] + s[:, jj] * w[ii])
        hessian[np.ix_(mean_pos, cov_pos)] += cross
        hessian[np.ix_(cov_pos, mean_pos)] += cross.T
        # covariance-covariance block
        f_ss = _trace_pairs(s, s, ii, jj, half)
        f_ts = _trace_pairs(t, s, ii, jj, half)
        block = 0.5 * n_k * f_ss - 0.5 * (f_ts + f_ts.T)
        hessian[np.ix_(cov_pos, cov_pos)] += block

    info = -hessian
    return 0.5 * (info + info.T)
