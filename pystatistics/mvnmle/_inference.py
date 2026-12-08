"""
Standard errors and confidence intervals for MVN MLE estimates.

Inputs are the fitted covariance ``sigma`` (p, p) and ``vcov``, the asymptotic
covariance of theta = [mu ; vech(Sigma)] (theta order as in ``_information``):
the inverse of the observed information.

Derived quantities use the delta method:

- standard deviation  sd_j = sqrt(sigma_jj):  se = se(sigma_jj) / (2 sd_j)
- correlation  r_ij = sigma_ij / sqrt(sigma_ii sigma_jj): gradient with respect
  to (sigma_ij, sigma_ii, sigma_jj) is
  (1 / sqrt(sigma_ii sigma_jj), -r_ij / (2 sigma_ii), -r_ij / (2 sigma_jj)).

Interval construction (each keeps the interval inside the parameter space):

- means, variances and covariances: Wald, estimate +/- z se
- standard deviations: Wald on the log scale, exp(log sd +/- z se / sd)
- correlations: Wald on Fisher's z scale, tanh(atanh r +/- z se / (1 - r^2))
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from pystatistics.core.exceptions import NumericalError
from pystatistics.mvnmle._information import vech_index


def invert_information(info: NDArray[np.float64]) -> NDArray[np.float64]:
    """Asymptotic covariance = inverse observed information.

    Raises ``NumericalError`` when the information is not positive definite
    (the estimate is not an interior maximum, or a parameter is unidentified).
    """
    try:
        chol = np.linalg.cholesky(info)
    except np.linalg.LinAlgError as exc:
        raise NumericalError(
            "The observed information matrix is not positive definite, so the "
            "estimates have no asymptotic covariance: the fit is not an interior "
            "maximum or some covariance entry is not identified (e.g. a variable "
            "pair never observed together)."
        ) from exc
    chol_inv = np.linalg.inv(chol)
    vcov = chol_inv.T @ chol_inv
    return 0.5 * (vcov + vcov.T)


def z_quantile(conf_level: float) -> float:
    """Two-sided normal quantile for ``conf_level``."""
    return float(norm.ppf(0.5 * (1.0 + conf_level)))


def mean_standard_errors(vcov: NDArray[np.float64], p: int) -> NDArray[np.float64]:
    """SE of each mean, shape (p,)."""
    return np.sqrt(np.diag(vcov)[:p])


def covariance_standard_errors(vcov: NDArray[np.float64], p: int) -> NDArray[np.float64]:
    """SE of each covariance entry, shape (p, p), symmetric."""
    var = np.diag(vcov)[p:]
    return np.sqrt(var[vech_index(p)])


def sd_standard_errors(
    sigma: NDArray[np.float64], vcov: NDArray[np.float64]
) -> NDArray[np.float64]:
    """SE of each standard deviation, shape (p,)."""
    p = sigma.shape[0]
    sd = np.sqrt(np.diag(sigma))
    var_se = covariance_standard_errors(vcov, p)
    return np.diag(var_se) / (2.0 * sd)


def correlation_standard_errors(
    sigma: NDArray[np.float64], vcov: NDArray[np.float64]
) -> NDArray[np.float64]:
    """SE of each correlation, shape (p, p), symmetric with zero diagonal."""
    p = sigma.shape[0]
    vidx = vech_index(p) + p
    var = np.diag(sigma)
    se = np.zeros((p, p))
    for i in range(p):
        for j in range(i):
            denom = np.sqrt(var[i] * var[j])
            r = sigma[i, j] / denom
            grad = np.array([1.0 / denom, -r / (2.0 * var[i]), -r / (2.0 * var[j])])
            pos = np.array([vidx[i, j], vidx[i, i], vidx[j, j]])
            v = grad @ vcov[np.ix_(pos, pos)] @ grad
            se[i, j] = se[j, i] = np.sqrt(max(v, 0.0))
    return se


def wald_interval(
    estimate: NDArray[Any], se: NDArray[Any], z: float
) -> NDArray[np.float64]:
    """``estimate +/- z se``, stacked on a new last axis of length 2."""
    return np.stack([estimate - z * se, estimate + z * se], axis=-1)


def sd_interval(sd: NDArray[np.float64], se: NDArray[np.float64], z: float) -> NDArray[np.float64]:
    """Log-scale interval for standard deviations, shape (p, 2)."""
    half = z * se / sd
    return np.stack([sd * np.exp(-half), sd * np.exp(half)], axis=-1)


def correlation_interval(
    corr: NDArray[np.float64], se: NDArray[np.float64], z: float
) -> NDArray[np.float64]:
    """Fisher-z interval for correlations, shape (p, p, 2); diagonal is [1, 1]."""
    p = corr.shape[0]
    off = ~np.eye(p, dtype=bool)
    lo = np.ones((p, p))
    hi = np.ones((p, p))
    r = corr[off]
    zr = np.arctanh(r)
    half = z * se[off] / (1.0 - r * r)
    lo[off] = np.tanh(zr - half)
    hi[off] = np.tanh(zr + half)
    return np.stack([lo, hi], axis=-1)
