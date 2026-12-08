"""
``logreg`` — Bayesian logistic-regression imputation for binary columns.

R mice's default for two-level factors. Fit a logistic regression of the binary
target on the predictors, draw the coefficients once from the posterior normal
approximation ``N(beta_hat, (X'WX)^{-1})``, then impute each missing row by a
Bernoulli draw with the predicted probability under the drawn coefficients.

Self-contained: a compact ridge-stabilised IRLS gives both the coefficients and
their covariance ``(X'WX)^{-1}`` directly, so this method does not depend on the
internals of the regression module. The target arrives as 0/1 class indices (the
chain maps the column's two category codes to indices) and the method returns
0/1 indices.
"""

from __future__ import annotations

import numpy as np

from pystatistics.mice.methods._glm_prior import slope_prior_precision

from pystatistics.mice._encode import add_intercept
from pystatistics.mice.methods._draw import mvn_draw
from pystatistics.mice.methods.registry import register

# Strength of the intercept's anchor toward the marginal logit (``_RIDGE * n``).
# The slopes carry the weakly-informative prior of methods/_glm_prior.py, which
# tames perfect / quasi-complete separation, where the unpenalised MLE diverges.
_RIDGE = 1e-5
_MAX_IRLS_ITER = 50
_IRLS_TOL = 1e-8
# Clamp the linear predictor so exp() can't overflow and weights stay positive.
_ETA_CLIP = 30.0
# Line-search halving budget (see the loop in ``_fit_logistic``).
_MAX_HALVINGS = 30


class LogregMethod:
    """Bayesian logistic-regression imputation (conforms to ImputationMethod)."""

    name = "logreg"
    target_kind = "binary"

    def impute(
        self,
        y_obs: np.ndarray,
        X_obs: np.ndarray,
        X_mis: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        y = np.asarray(y_obs, dtype=np.float64)  # 0/1 indices
        beta_hat, cov = _fit_logistic(y, X_obs)
        beta_star = mvn_draw(beta_hat, cov, rng)

        eta = np.clip(add_intercept(X_mis) @ beta_star, -_ETA_CLIP, _ETA_CLIP)
        p = 1.0 / (1.0 + np.exp(-eta))
        return (rng.random(p.shape[0]) < p).astype(np.intp)


def _fit_logistic(y: np.ndarray, X: np.ndarray):
    """Ridge-stabilised IRLS for logistic regression.

    Returns ``(beta_hat, cov)`` where ``cov = (X'WX + ridge)^{-1}`` is the
    coefficient covariance used for the posterior draw.
    """
    Xa = add_intercept(X)
    n, k = Xa.shape

    # A GENUINE ridge penalty toward a weakly-informative centre, not just a
    # Hessian damper. The old code added the ridge to X'WX only, leaving the
    # gradient X'(y-p); at convergence (delta -> 0) that solves the UNPENALISED
    # score equation, so under (quasi-)complete separation beta still diverged
    # and the imputed column collapsed onto one class. Here the penalty enters
    # the gradient too (``- R @ (beta - beta0)``), so the fit stays finite and,
    # under separation, shrinks toward ``beta0`` = [logit(marginal rate), 0, ...]
    # — reproducing the observed marginal rather than collapsing or over-
    # dispersing. This mirrors what ``polr``'s in-objective l2 penalty achieves.
    #
    # Penalty: each SLOPE gets the weakly-informative Normal(0, 2.5^2) prior on
    # Gelman et al. (2008) units (methods/_glm_prior.py) — scale-equivariant,
    # weak on well-identified fits, and a fixed strength on dummies so the fit
    # stays finite under (quasi-)complete separation. The intercept is anchored
    # toward the marginal logit at the small strength ``_RIDGE * n`` so the
    # baseline rate is preserved, not shrunk to 0.5.
    ridge = np.diag(np.concatenate(
        [[_RIDGE * max(n, 1)], slope_prior_precision(Xa[:, 1:])]
    ))

    pbar = float(np.clip(np.mean(y), 1.0 / (n + 2.0), 1.0 - 1.0 / (n + 2.0)))
    beta0 = np.zeros(k, dtype=np.float64)
    beta0[0] = np.log(pbar / (1.0 - pbar))  # marginal-rate intercept, zero slopes
    beta = beta0.copy()

    # Line-search objective: the penalised NLL, via a stable log-sigmoid
    # identity (no exp overflow at any finite eta). Strictly convex and
    # coercive (every coordinate penalised), so a decreasing step always
    # exists and accepted iterates stay bounded.
    def _pen_nll(b: np.ndarray) -> float:
        eta_raw = Xa @ b
        fit = float(np.sum((1.0 - y) * eta_raw + np.logaddexp(0.0, -eta_raw)))
        dev = b - beta0
        return fit + 0.5 * float(dev @ (ridge @ dev))

    f0 = _pen_nll(beta)
    XtWX = Xa.T @ Xa + ridge  # bound in case the loop body never runs
    for _ in range(_MAX_IRLS_ITER):
        eta = np.clip(Xa @ beta, -_ETA_CLIP, _ETA_CLIP)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1.0 - p), 1e-9, None)
        XtWX = Xa.T @ (w[:, None] * Xa) + ridge
        grad = Xa.T @ (y - p) - ridge @ (beta - beta0)
        delta = np.linalg.solve(XtWX, grad)
        # Halving line search (the polyreg/polr globalisation): accept the
        # first step that decreases the penalised NLL. Full steps descend on
        # well-identified fits, so those trajectories are unchanged; without
        # this the undamped iteration OSCILLATES on ill-conditioned designs
        # (structurally-zero dummy columns once diluted the mean-moment ridge) and
        # stops at the cap on a wildly non-stationary iterate — measured
        # |beta| ~ 1e5 with penalised |grad| ~ 1.4e4 on GSS n=50k survey
        # columns, where the true penalised optimum has |beta| ~ 8.
        step, accepted = 1.0, False
        slack = 1e-8 * (1.0 + abs(f0))
        for _ in range(_MAX_HALVINGS):
            f1 = _pen_nll(beta + step * delta)
            if np.isfinite(f1) and f1 <= f0 + slack:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break  # genuinely degenerate; keep the last (finite) iterate
        beta = beta + step * delta
        f0 = f1
        if np.max(np.abs(step * delta)) < _IRLS_TOL:
            break

    cov = np.linalg.inv(XtWX)
    return beta, cov


register(LogregMethod())
