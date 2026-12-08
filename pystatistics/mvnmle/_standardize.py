"""
Internal column standardization for the iterative MVN MLE solvers.

The iterative solvers ('direct' and 'em') fit the model to the data after each
column is centered at its observed mean and divided by its observed standard
deviation, then map the estimates back to the original units. Because the
multivariate normal family is closed under affine maps of the variables, this
changes neither the estimand nor the maximum-likelihood estimate:

    if  Z = (Y - c) / s  (columnwise),  then
    mu_Y    = c + s * mu_Z,
    Sigma_Y = diag(s) Sigma_Z diag(s),
    loglik_Y = loglik_Z - sum_j n_obs_j * log(s_j),

where n_obs_j is the number of observed entries in column j (each observed
entry contributes one Jacobian factor 1/s_j to the density).

What it does change is the conditioning of the optimization. On raw data whose
columns differ in scale by orders of magnitude (e.g. triglycerides in mg/dL
next to HbA1c in percentage points) the quasi-Newton iteration starts from a
badly scaled curvature model and can exhaust its iteration budget before
reaching the optimum; on standardized data it converges in a few dozen
iterations. For EM it makes the absolute parameter-change convergence test
scale-free, as R's norm package does by standardizing internally.

Contract
--------
``column_scaling(data)`` takes the raw (n, p) data with NaN for missing values,
in which every column has at least one observed entry (guaranteed by
``MVNDesign``). Columns with zero observed spread (only reachable when the
caller passed ``force=True`` past the zero-variance guard) keep scale 1, so
they are centered but not divided by zero.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pystatistics.core.result import Result
from pystatistics.mvnmle.design import MVNDesign
from pystatistics.mvnmle.solution import MVNParams


@dataclass(frozen=True)
class ColumnScaling:
    """Per-column center, scale, and observed count used to standardize."""
    center: NDArray[np.floating[Any]]
    scale: NDArray[np.floating[Any]]
    n_observed: NDArray[np.integer[Any]]


def column_scaling(data: NDArray[np.floating[Any]]) -> ColumnScaling:
    """Observed mean and observed standard deviation (ddof=0) of each column."""
    observed = ~np.isnan(data)
    n_observed = observed.sum(axis=0)
    center = np.nanmean(data, axis=0)
    scale = np.nanstd(data, axis=0)
    # Zero spread: only reachable under force=True (the zero-variance guard
    # raises otherwise). Dividing by it is undefined; keep such columns in
    # their own units. The guard's warning already tells the user.
    scale = np.where(scale > 0.0, scale, 1.0)
    return ColumnScaling(center=center, scale=scale, n_observed=n_observed)


def standardize_design(design: MVNDesign, scaling: ColumnScaling) -> MVNDesign:
    """Return a design whose columns are ``(column - center) / scale``."""
    z = (design.data - scaling.center) / scaling.scale
    return design.with_data(z)


def unstandardize_result(
    result: Result[MVNParams], scaling: ColumnScaling
) -> Result[MVNParams]:
    """Map a fit on standardized data back to the original units.

    The convergence flag, iteration count, and gradient norm are properties
    of the optimization and are carried over unchanged; the gradient norm is
    therefore the one the optimizer tested, on the standardized problem.
    """
    params = result.params
    s = scaling.scale
    muhat = scaling.center + s * params.muhat
    sigmahat = params.sigmahat * np.outer(s, s)
    sigmahat = 0.5 * (sigmahat + sigmahat.T)
    loglik = float(params.loglik - np.sum(scaling.n_observed * np.log(s)))
    info = dict(result.info)
    info['standardized'] = True
    return replace(
        result,
        params=replace(params, muhat=muhat, sigmahat=sigmahat, loglik=loglik),
        info=info,
    )
