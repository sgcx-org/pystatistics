"""
Per-coefficient ridge for the Gaussian posterior draw behind ``norm``/``pmm``.

The linear draw carries a tiny ridge for numerical stability. The penalty on
coefficient ``c`` is

    lambda_c = rho * d_c,      d_c = sum_i X_ic^2  (the c-th diagonal of X'X)

i.e. the penalty matrix is ``rho * Diag(X'X)``. This is the form R's ``mice``
uses in its ``estimice`` fallback, and it is **scale-equivariant**: rescaling a
predictor column ``X_c -> a X_c`` rescales its coefficient ``beta_c -> beta_c/a``
and leaves every fitted value, and therefore every imputation, unchanged.

Versions up to 7.0.0 used a single scalar ``rho * mean_c(d_c)`` for every
coefficient (the discrete-outcome models used the analogous scalar; they now
carry the slope prior of ``methods/_glm_prior.py`` instead). That penalty is
not scale-equivariant: on data whose columns differ in scale it shrinks the
coefficients of small-scale columns (and the intercept) by orders of magnitude
more than ``rho``, biasing the imputation model.

Structurally-zero columns (``d_c == 0``, e.g. an empty dummy level among the
observed rows) carry no information about their coefficient. They keep the old
fallback strength ``rho * mean(d)`` so the coefficient stays identified and its
posterior draw keeps the scale it had before. This is the only place the
penalty depends on other columns, and it only affects coefficients the data say
nothing about.
"""

from __future__ import annotations

import numpy as np

# Relative ridge strength, matching R mice's default ``ridge = 1e-5``.
DEFAULT_RIDGE = 1e-5


def column_sumsq_safe(X: np.ndarray, floor: float = 0.0) -> np.ndarray:
    """Column sums of squares ``d_c``, with zero columns replaced by the mean.

    Parameters
    ----------
    X : (n, k) array
        Design matrix (with an intercept column if the model has one).
    floor : float
        Lower bound applied to the fallback value, so an all-zero design still
        yields a strictly positive penalty.

    Returns
    -------
    (k,) array of strictly positive values (when ``floor > 0`` or some column is
    non-zero).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    d = np.sum(X * X, axis=0)
    if d.size == 0:
        return d
    fallback = max(float(np.mean(d)), floor)
    return np.where(d > 0.0, d, fallback)
