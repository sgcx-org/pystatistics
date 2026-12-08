"""
Rubin's rules — combine analyses across the ``m`` completed datasets.

Multiple imputation is only complete once the ``m`` separate analyses are pooled
into a single inference. The user fits their model on each completed dataset and
collects, for each quantity of interest, a point estimate ``Q_i`` and its
squared standard error ``U_i`` (the within-imputation variance). ``pool``
combines them with Rubin's (1987) rules:

    Qbar = mean(Q_i)                         pooled point estimate
    Ubar = mean(U_i)                         within-imputation variance
    B    = var(Q_i)        (ddof=1)          between-imputation variance
    T    = Ubar + (1 + 1/m) B                total variance
    SE   = sqrt(T)

with Barnard & Rubin (1999) degrees of freedom (so finite complete-data df are
respected), and the standard derived diagnostics: relative increase in variance
(``riv``), ``lambda``, and the fraction of missing information (``fmi``).

This module is method- and backend-agnostic: it pools numbers, so it is
unchanged by Stage 2 (GPU) or Stage 3 (categorical methods).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from pystatistics.core.exceptions import ValidationError
from pystatistics.core.result import SolutionReprMixin
from pystatistics.core.summary import Summary


@dataclass(frozen=True)
class PooledSolution(SolutionReprMixin):
    """Pooled estimate(s) and inference from Rubin's rules.

    Each field is a scalar when a single quantity was pooled, or a vector
    (one entry per quantity) when several were pooled together.
    """

    estimate: NDArray[np.floating[Any]] | float             # Qbar
    standard_errors: NDArray[np.floating[Any]] | float       # sqrt(T)
    df: NDArray[np.floating[Any]] | float                    # Barnard-Rubin df
    ci_lower: NDArray[np.floating[Any]] | float
    ci_upper: NDArray[np.floating[Any]] | float
    within: NDArray[np.floating[Any]] | float      # Ubar
    between: NDArray[np.floating[Any]] | float      # B
    total: NDArray[np.floating[Any]] | float        # T
    riv: NDArray[np.floating[Any]] | float          # relative increase in variance
    lambda_: NDArray[np.floating[Any]] | float      # proportion of variance from missingness
    fmi: NDArray[np.floating[Any]] | float          # fraction of missing information
    n_imputations: int
    conf_level: float

    @property
    def conf_int(self) -> NDArray[np.floating[Any]]:
        """Confidence intervals as a ``(k, 2)`` array of ``[lower, upper]`` rows.

        One row per pooled estimate (``k`` rows), even for a single scalar
        estimate (which yields a ``(1, 2)`` array).
        """
        lo = np.atleast_1d(self.ci_lower)
        hi = np.atleast_1d(self.ci_upper)
        return np.column_stack([lo, hi])

    def summary(self) -> Summary:
        """R-style summary of the pooled inference (mirrors ``mice::summary.mipo``).

        One row per pooled quantity: estimate, standard error, Barnard-Rubin
        df, the confidence interval at level ``conf_level``, and the fraction of
        missing information. See ``pystatistics.mice._summary``.
        """
        from pystatistics.mice._summary import pooled_summary
        return pooled_summary(self)


def pool(
    estimates,
    variances,
    *,
    df_complete: float | None = None,
    conf_level: float = 0.95,
) -> PooledSolution:
    """Pool ``m`` estimates and their variances with Rubin's rules.

    Parameters
    ----------
    estimates : array-like
        Point estimates. Shape ``(m,)`` for a single quantity, or ``(m, k)`` to
        pool ``k`` quantities at once (e.g. all coefficients of a regression).
    variances : array-like
        Within-imputation variances ``U_i`` — the *squared* standard errors of
        the corresponding estimates. Same shape as ``estimates``.
    df_complete : float, optional
        Complete-data degrees of freedom (e.g. ``n - p`` for a linear model).
        Used for the Barnard-Rubin df adjustment. If None, treated as infinite
        (no small-sample adjustment), which reduces to the classic Rubin df.
    conf_level : float
        Confidence level for the confidence interval (default 0.95 -> 95% CI).

    Returns
    -------
    PooledSolution
    """
    Q = np.asarray(estimates, dtype=np.float64)
    U = np.asarray(variances, dtype=np.float64)

    scalar_input = Q.ndim == 1
    if scalar_input:
        Q = Q[:, None]
        U = U[:, None]
    if Q.ndim != 2:
        raise ValidationError(
            f"estimates must be 1D (m,) or 2D (m, k), got {Q.ndim}D"
        )
    if U.shape != Q.shape:
        raise ValidationError(
            f"variances shape {U.shape} must match estimates shape {Q.shape}"
        )

    m = Q.shape[0]
    if m < 1:
        raise ValidationError("need at least one imputation to pool")
    if np.any(U < 0):
        raise ValidationError("variances must be non-negative (they are squared SEs)")
    if not (0.0 < conf_level < 1.0):
        raise ValidationError(f"conf_level must be in (0, 1), got {conf_level}")

    df_complete_val = np.inf if df_complete is None else float(df_complete)
    if df_complete_val <= 0:
        raise ValidationError(f"df_complete must be positive, got {df_complete}")

    qbar = Q.mean(axis=0)
    ubar = U.mean(axis=0)
    # Between-imputation variance needs m >= 2; with m == 1 there is no
    # between-imputation component (B = 0).
    between = Q.var(axis=0, ddof=1) if m > 1 else np.zeros_like(qbar)

    total = ubar + (1.0 + 1.0 / m) * between
    se = np.sqrt(total)

    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(total > 0, (1.0 + 1.0 / m) * between / total, 0.0)
        # riv is DERIVED from lambda so the two can never disagree:
        #   lambda = riv / (1 + riv)  <=>  riv = lambda / (1 - lambda),
        # which is +inf when lambda == 1 (ubar == 0: all variance is
        # between-imputation). Computing riv independently from ubar (the old
        # code) made riv == 0 while lambda == 1 in exactly that degenerate case.
        riv = np.where(lam < 1.0, lam / (1.0 - lam), np.inf)

    # Zero within-imputation variance with positive between-imputation variance
    # is a degenerate pooling input (the per-imputation analyses reported zero
    # standard error): riv is infinite, fmi == 1, and with finite df_complete the
    # Barnard-Rubin df collapses to 0 so the CI is undefined. Surface it loudly
    # (Rule 1) rather than returning a silent NaN interval.
    degenerate = (ubar == 0.0) & (between > 0.0)
    if np.any(degenerate):
        warnings.warn(
            f"Within-imputation variance is zero for {int(np.sum(degenerate))} "
            "pooled quantity(ies) while between-imputation variance is positive: "
            "the relative increase in variance is infinite and the confidence "
            "interval is undefined (fraction of missing information = 1). This "
            "usually means the per-imputation analyses reported a zero standard "
            "error.",
            stacklevel=2,
        )

    df = _barnard_rubin_df(m, lam, df_complete_val)
    with np.errstate(divide="ignore", invalid="ignore"):
        fmi = np.where(
            np.isinf(riv), 1.0, (riv + 2.0 / (df + 3.0)) / (riv + 1.0)
        )

    # t-based CI; scipy handles df = inf as the normal limit.
    tail = (1.0 + conf_level) / 2.0
    tcrit = stats.t.ppf(tail, df)
    ci_low = qbar - tcrit * se
    ci_high = qbar + tcrit * se

    def out(x):
        return float(x[0]) if scalar_input else x

    return PooledSolution(
        estimate=out(qbar),
        standard_errors=out(se),
        df=out(df),
        ci_lower=out(ci_low),
        ci_upper=out(ci_high),
        within=out(ubar),
        between=out(between),
        total=out(total),
        riv=out(riv),
        lambda_=out(lam),
        fmi=out(fmi),
        n_imputations=m,
        conf_level=conf_level,
    )


def _barnard_rubin_df(m: int, lam: NDArray, df_complete: float) -> NDArray:
    """Barnard & Rubin (1999) degrees of freedom.

    Reduces to the classic Rubin df ``(m-1)/lambda^2`` as ``df_complete -> inf``.
    Handles ``lambda == 0`` (no between-imputation variance) by returning
    ``df_complete`` — the complete-data df — which is the correct limit.
    """
    lam = np.asarray(lam, dtype=np.float64)
    if m <= 1:
        return np.full_like(lam, df_complete)

    # Where lambda == 0, df_old is infinite; guard the division.
    with np.errstate(divide="ignore", invalid="ignore"):
        df_old = np.where(lam > 0, (m - 1) / np.square(lam), np.inf)

    if np.isinf(df_complete):
        return df_old

    df_obs = (df_complete + 1.0) / (df_complete + 3.0) * df_complete * (1.0 - lam)
    with np.errstate(divide="ignore", invalid="ignore"):
        df = np.where(
            np.isinf(df_old),
            df_obs,
            df_old * df_obs / (df_old + df_obs),
        )
    return df
