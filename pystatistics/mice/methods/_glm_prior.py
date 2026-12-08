"""
Weakly-informative slope prior for the discrete-outcome MICE models
(``logreg``, ``polyreg``, ``polr``).

Each slope gets an independent Normal(0, tau^2) prior with tau = 2.5 on the
scale of Gelman et al. (2008), "A weakly informative default prior distribution
for logistic and other regression models", Ann. Appl. Stat. 2(4):1360-1383:

  * a predictor taking exactly two distinct values (e.g. a dummy) is measured in
    units of its range, so a slope is a change in log-odds between the two
    values;
  * any other predictor is measured in units of two standard deviations, so a
    slope is a change in log-odds per 2 sd.

Writing ``s_c`` for that unit (``range_c`` or ``2 * sd_c``), the prior on the
original-scale slope ``beta_c`` is Normal(0, (tau / s_c)^2), i.e. the penalty

    0.5 * lambda_c * beta_c^2,      lambda_c = (s_c / tau)^2.

Properties:

  * **Scale-equivariant.** Rescaling a predictor ``x_c -> a x_c`` (a > 0)
    rescales ``s_c -> a s_c`` and ``beta_c -> beta_c / a``, leaving the penalty,
    the fitted probabilities and the imputations unchanged.
  * **Separation-safe.** A 0/1 dummy always receives ``lambda = 1/tau^2 = 0.16``
    however rare it is, so under (quasi-)complete separation the slope stays
    finite and its posterior draw stays bounded. A penalty proportional to the
    column's sum of squares (``rho * sum_i x_ic^2``) is equivariant too, but
    vanishes for rare dummies — exactly where separation occurs.
  * **Weak on identified fits.** For a well-identified slope the likelihood
    curvature grows with n while ``lambda_c`` does not, so the prior's influence
    is O(1/n).

Deviations from Gelman et al.'s default, stated so they are not mistaken for
an implementation of it:

  * Normal rather than Cauchy (Student-t, 1 df) prior. Gelman et al. recommend
    the Cauchy and also study the normal (``bayesglm(prior.df = Inf)``). The
    normal keeps the penalised objective strictly convex, which the batched
    Newton fits with a halving line search rely on.
  * Intercepts are handled by each model as before (``logreg`` anchors its
    intercept toward the marginal logit at a tiny strength; ``polyreg`` and
    ``polr`` leave intercepts/thresholds unpenalised), not with Gelman's
    Cauchy(0, 10).
  * The posterior draw is the usual normal approximation at the posterior mode.

A predictor that is constant among the observed rows carries no information
about its slope; it gets ``s_c = 1`` (``lambda = 0.16``) so the slope stays
identified at the prior.
"""

from __future__ import annotations

import numpy as np

# Prior scale tau (Gelman et al. 2008).
PRIOR_SCALE = 2.5


def slope_units(X: np.ndarray) -> np.ndarray:
    """Gelman unit ``s_c`` per column: range for two-valued columns, 2 * sd
    (sample sd) otherwise, 1 for constant columns.

    Parameters
    ----------
    X : (n, q) array of predictors (no intercept column).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    n, q = X.shape
    if q == 0:
        return np.ones(0, dtype=np.float64)
    if n == 0:
        return np.ones(q, dtype=np.float64)
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    rng_c = hi - lo
    two_valued = np.all((X == lo) | (X == hi), axis=0) & (rng_c > 0)
    sd = X.std(axis=0, ddof=1) if n > 1 else np.zeros(q)
    units = np.where(two_valued, rng_c, 2.0 * sd)
    return np.where(units > 0.0, units, 1.0)


def slope_prior_precision(X: np.ndarray, tau: float = PRIOR_SCALE) -> np.ndarray:
    """Prior precision ``lambda_c = (s_c / tau)^2`` for each slope column of
    ``X`` (no intercept column). See the module docstring."""
    if not tau > 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    return (slope_units(X) / tau) ** 2
