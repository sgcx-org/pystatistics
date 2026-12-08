"""
``polr`` — proportional-odds (ordinal logistic) imputation for ordered
categorical columns (R mice's default for ordered factors).

Fits a proportional-odds model of the ordered target on the predictors (reusing
pystatistics' R-validated ``ordinal`` module) with a small ridge penalty on the
slopes, draws the threshold and slope parameters jointly from their posterior
normal approximation, computes category probabilities for the missing rows, and
samples a category per row.

The ridge matters here because chained equations routinely drive an ordinal
column into (quasi-)complete separation against continuous predictors. Without
it the unpenalised slopes diverge, the optimizer burns its full iteration budget,
and the fit is rejected for a predictor-blind marginal draw — silently degrading
``polr`` to a non-conditional imputer on exactly the fits where it is selected.
The penalty keeps the fit finite, fast, and predictor-aware. The GPU backend in
``backends/_gpu_polr.py`` mirrors this slope ridge AND additionally globalises
its Newton iteration with a line search — the latter is what bounds the
*unpenalised thresholds*, which a slope ridge alone cannot (the dominant runaway
on imbalanced ordinals); here L-BFGS-B's own line search already provides it.

The target arrives as consecutive ``0..K-1`` class indices (ordered) and the
method returns indices; the chain maps to/from the column's category codes.

Drawn thresholds are not guaranteed to stay ordered, which can make an
individual category probability slightly negative; ``sample_categories`` clips
and renormalises, so sampling stays valid.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from pystatistics.core.exceptions import (
    ConvergenceError,
    NumericalError,
    ValidationError,
)
from pystatistics.mice.methods._draw import (
    marginal_indices,
    mvn_draw,
    sample_categories,
)
from pystatistics.mice.methods._glm_prior import PRIOR_SCALE, slope_units
from pystatistics.mice.methods.registry import register

# Relative ridge on the slope coefficients, mirroring the logreg/polyreg
# near-separation stabiliser. Chained equations routinely drive an ordinal
# column into (quasi-)complete separation against continuous predictors (sparse
# extreme categories perfectly ordered by a numeric covariate); the unpenalised
# proportional-odds slopes then diverge, L-BFGS-B runs to max_iter, and the fit
# is rejected for a predictor-blind marginal draw. The penalty
# 0.5 * sum_c lambda_c * beta_c^2 keeps the fit finite and predictor-aware.
# lambda_c is the weakly-informative Normal(0, 2.5^2) slope prior on Gelman et
# al. (2008) units (methods/_glm_prior.py): scale-equivariant, O(1/n) on
# well-identified slopes, and a fixed strength on dummies so separated fits
# stay finite (which is what lets L-BFGS-B converge in tens of iterations
# instead of 200).
#
# ``ordinal.polr`` takes a single scalar ``l2``, so the per-slope prior is
# applied exactly by fitting on predictors expressed in Gelman units,
# ``X~_c = X_c / s_c``, with ``l2 = 1/tau^2``: the penalty 0.5*||beta~||^2/tau^2
# equals 0.5*sum_c (s_c/tau)^2 beta_c^2 with beta_c = beta~_c / s_c, and the
# linear predictor X~ beta~ = X beta.

# Investigated (not a bug): the secondary issue-#8 claim that this ridge
# over-shrinks the dominant slope and over-disperses imputations on quasi-
# separated ordinals does NOT hold. Against an R ``mice`` oracle (GSS, CSES) the
# fit reproduces the observed marginal in-sample even under separation (thresholds
# are unpenalised), the posterior draw stays well-conditioned, and the
# pystatistics/R differences trace to R's structural choices (per-column
# collinearity pruning, mice's own ridge, R's *improper* point-estimate polr
# draw) — not this ridge. Lowering ``lambda`` toward the PD floor makes the R
# agreement *worse*. Do not "fix" this without re-running that oracle. The pinned
# behaviour lives in ``tests/mice/test_polr_ridge_characterization.py``.


@dataclass(frozen=True)
class PenalisedPolrFit:
    """Penalised proportional-odds MLE in the ORIGINAL predictor coordinates."""

    threshold_values: np.ndarray   # (K-1,)
    coefficients: np.ndarray       # (q,) slopes on the original columns
    vcov: np.ndarray               # (K-1+q, K-1+q), order [thresholds, slopes]


def _penalised_fit(y: np.ndarray, X: np.ndarray) -> PenalisedPolrFit:
    """The MICE ``polr`` fit: proportional-odds posterior mode under the
    weakly-informative Normal(0, 2.5^2) slope prior on Gelman units.

    Fitted on ``X / s`` with ``l2 = 1/tau^2`` (see the note above), then mapped
    back: ``beta = beta~ / s`` and ``vcov = J vcov~ J`` with
    ``J = Diag(1, ..., 1, 1/s)``. Raises whatever ``ordinal.polr`` raises."""
    from pystatistics.ordinal import polr as fit_polr

    X = np.asarray(X, dtype=np.float64)
    units = slope_units(X)
    fit = fit_polr(y, X / units, l2=1.0 / PRIOR_SCALE**2)
    alpha = np.asarray(fit.threshold_values, dtype=np.float64)
    J = np.concatenate([np.ones(alpha.shape[0]), 1.0 / units])
    return PenalisedPolrFit(
        threshold_values=alpha,
        coefficients=np.asarray(fit.coefficients, dtype=np.float64) / units,
        vcov=J[:, None] * np.asarray(fit.vcov, dtype=np.float64) * J[None, :],
    )


class PolrMethod:
    """Proportional-odds ordinal imputation (conforms to ImputationMethod)."""

    name = "polr"
    target_kind = "ordered"

    def impute(
        self,
        y_obs: np.ndarray,
        X_obs: np.ndarray,
        X_mis: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        from pystatistics.ordinal._likelihood import _cumulative_probs_vectorized
        from pystatistics.regression.families import LogitLink

        y = np.asarray(y_obs, dtype=np.intp)
        n_levels = int(y.max()) + 1  # all K levels are present among observed
        X_obs = np.asarray(X_obs, dtype=np.float64)
        X_mis = np.asarray(X_mis, dtype=np.float64)

        # polr carries thresholds as intercepts, so X has no intercept column.
        # A small ridge on the slopes keeps the fit finite and well-conditioned
        # under the (quasi-)separation chained equations routinely induce, so the
        # optimizer converges quickly and the conditional model stays usable.
        # The marginal-draw fallback below is retained as a last-resort guard for
        # genuinely degenerate sub-problems (e.g. n_obs < n_params); with the
        # ridge it should essentially never fire. Rule-1 documented exception:
        # not silent, and local (the next sweep retries the full model).
        try:
            fit = _penalised_fit(y, X_obs)
        except (
            ConvergenceError,
            NumericalError,
            ValidationError,
            np.linalg.LinAlgError,
        ) as exc:
            warnings.warn(
                f"polr fit failed ({type(exc).__name__}); using a "
                f"marginal draw for this sweep step.",
                UserWarning,
                stacklevel=2,
            )
            return marginal_indices(y, X_mis.shape[0], rng)

        alpha = fit.threshold_values        # (K-1,)
        beta = fit.coefficients             # (q,)

        # Joint posterior draw of [thresholds, slopes]; vcov is in that order.
        n_thresh = alpha.shape[0]
        theta_star = mvn_draw(np.concatenate([alpha, beta]), fit.vcov, rng)
        alpha_star = theta_star[:n_thresh]
        beta_star = theta_star[n_thresh:]

        eta = X_mis @ beta_star
        probs = _cumulative_probs_vectorized(
            alpha_star, eta, LogitLink(), n_levels
        )                                    # (n_mis, K)
        return sample_categories(np.asarray(probs), rng)


register(PolrMethod())
