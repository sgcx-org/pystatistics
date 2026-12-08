"""
Linear regression parameter payload and solution.

LinearParams: immutable data computed by backends.
LinearSolution: user-facing results with R-style summary.
"""

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING
import numpy as np
from numpy.typing import NDArray

from pystatistics.core.result import Result, SolutionReprMixin
from pystatistics.core.summary import Summary

if TYPE_CHECKING:
    from pystatistics.regression.design import Design


@dataclass(frozen=True)
class LinearParams:
    """
    Parameter payload for linear regression.

    This is the immutable data computed by backends.
    """
    coefficients: NDArray[np.floating[Any]]
    residuals: NDArray[np.floating[Any]]
    fitted_values: NDArray[np.floating[Any]]
    rss: float
    tss: float
    rank: int
    df_residual: int


@dataclass
class LinearSolution(SolutionReprMixin):
    """
    User-facing regression results.

    Wraps the backend Result and provides convenient accessors
    for all regression outputs including standard errors and t-statistics.
    """
    _result: Result[LinearParams]
    _design: 'Design'

    # Optional variable names (set by fit() via names= kwarg)
    _names: tuple[str, ...] | None = None

    # Confidence level for conf_int (set by fit() via conf_level= kwarg).
    _conf_level: float = 0.95

    # Cached computations
    _standard_errors: NDArray[np.floating[Any]] | None = None
    _t_statistics: NDArray[np.floating[Any]] | None = None
    _p_values: NDArray[np.floating[Any]] | None = None
    _vcov: NDArray[np.floating[Any]] | None = None

    @property
    def coefficients(self) -> NDArray[np.floating[Any]]:
        return self._result.params.coefficients

    @property
    def coef(self) -> dict[str, float]:
        """Named coefficient mapping (like R's coef() or statsmodels .params).

        Returns dict mapping variable names to coefficient values.
        Falls back to 'B[0]', 'B[1]'... when names are not available.
        """
        return dict(zip(self.parameter_names, self.coefficients.tolist()))

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Coefficient labels: the keys of ``coef``, and the row/column order
        of ``vcov`` and ``standard_errors``. ``B[i]`` when no names were given.
        """
        if self._names:
            return tuple(self._names)
        return tuple(f"B[{i}]" for i in range(len(self.coefficients)))

    @property
    def vcov(self) -> NDArray[np.floating[Any]]:
        """Covariance matrix of the coefficients, ``sigma^2 (X'WX)^{-1}``.

        ``sigma^2 = RSS / df_residual``; ``W`` holds the prior weights (identity
        for OLS). Shape (p, p), ordered as ``parameter_names``, and
        ``standard_errors == sqrt(diag(vcov))``. Matches R's ``vcov(lm)``.

        Raises ``SingularMatrixError`` for a rank-deficient fit (R would
        return NA rows for the aliased coefficients), and ``ValidationError``
        for a penalized (ridge) fit or one with no residual degrees of freedom.
        """
        if self._vcov is None:
            self._vcov = self._compute_vcov()
        return self._vcov

    def _compute_vcov(self) -> NDArray[np.floating[Any]]:
        from pystatistics.regression._vcov import (
            check_vcov_defined, vcov_from_gram, vcov_from_qr,
        )
        info = self._result.info
        has_qr = info.get('R') is not None and info.get('pivot') is not None
        check_vcov_defined(
            penalized=bool(info.get('penalized')),
            rank=self.rank if has_qr else None,
            pivot=info.get('pivot'),
            names=self.parameter_names,
            model="linear model",
        )
        df = self.df_residual
        if df <= 0:
            from pystatistics.core.exceptions import ValidationError
            raise ValidationError(
                "vcov is not defined with no residual degrees of freedom "
                f"(n - rank = {df}): sigma^2 cannot be estimated."
            )
        sigma_sq = self.rss / df
        R = info.get('R')
        pivot = info.get('pivot')
        if R is not None and pivot is not None:
            return vcov_from_qr(R, pivot, sigma_sq)
        # GPU backends keep no QR factor: invert a float64 Gram recomputed on
        # the host (never the backend's float32 device Gram; see
        # standard_errors).
        weights = info.get('weights')
        if weights is None:
            gram = self._design.XtX()
        else:
            X = self._design.X
            w = np.asarray(weights, dtype=np.float64)
            gram = X.T @ (w[:, None] * X)
        return vcov_from_gram(gram, sigma_sq)

    @property
    def residuals(self) -> NDArray[np.floating[Any]]:
        return self._result.params.residuals

    @property
    def fitted_values(self) -> NDArray[np.floating[Any]]:
        return self._result.params.fitted_values

    @property
    def rss(self) -> float:
        return self._result.params.rss

    @property
    def tss(self) -> float:
        return self._result.params.tss

    @property
    def r_squared(self) -> float:
        if self.tss == 0:
            return 1.0 if self.rss == 0 else 0.0
        return 1.0 - (self.rss / self.tss)

    @property
    def adjusted_r_squared(self) -> float:
        n = self._design.n
        p = self._result.params.rank
        if n - p <= 0 or self.tss == 0:
            return self.r_squared
        return 1.0 - (1.0 - self.r_squared) * (n - 1) / (n - p)

    @property
    def residual_std_error(self) -> float:
        df = self._result.params.df_residual
        if df <= 0:
            return 0.0
        return float(np.sqrt(self.rss / df))

    @property
    def hat_values(self) -> NDArray[np.floating[Any]]:
        """Leverage (hat-matrix diagonal): ``h_i = x_i' (X'X)^{-1} x_i`` (WLS-
        weighted when ``weights`` were supplied). Matches R's ``hatvalues.lm``.
        """
        hat = self._result.info.get('hat')
        if hat is None:
            return np.full(self._design.n, np.nan, dtype=np.float64)
        return np.asarray(hat)

    @property
    def cooks_distance(self) -> NDArray[np.floating[Any]]:
        """Cook's distance: ``D_i = e_i^2 h_i / ((1-h_i)^2 p s^2)`` with residuals
        ``e``, leverage ``h``, rank ``p`` and ``s^2 = RSS/df``. Matches R's
        ``cooks.distance.lm``.
        """
        h = self.hat_values
        e = self.residuals
        p = self._result.params.rank
        s2 = self.residual_std_error ** 2
        with np.errstate(divide='ignore', invalid='ignore'):
            d = e ** 2 * h / ((1.0 - h) ** 2 * p * s2)
        return np.where(np.isfinite(d), d, np.nan)

    @property
    def residuals_standardized(self) -> NDArray[np.floating[Any]]:
        """Internally studentized residuals: ``e_i / (s sqrt(1-h_i))``, ``s^2 =
        RSS/df``. Matches R's ``rstandard.lm``.
        """
        h = self.hat_values
        e = self.residuals
        s = self.residual_std_error
        with np.errstate(divide='ignore', invalid='ignore'):
            r = e / (s * np.sqrt(1.0 - h))
        return np.where(np.isfinite(r), r, np.nan)

    @property
    def standard_errors(self) -> NDArray[np.floating[Any]]:
        """Standard errors of the coefficients.

        For a full-rank fit, exactly ``sqrt(diag(vcov))`` (see ``vcov`` for how
        the covariance is computed on CPU and GPU). For a rank-deficient fit the
        aliased coefficients get NaN and the estimable ones their usual SE;
        penalized (ridge) fits and fits with no residual df get NaN throughout.
        """
        if self._standard_errors is not None:
            return self._standard_errors

        p = len(self.coefficients)

        # A penalized (ridge) fit is a biased estimator; the ordinary
        # (X'X)^{-1}σ² standard errors are not valid for it, so we do not report
        # them. NaN here propagates to t-stats/p-values and shows as "NA" in the
        # summary — honest rather than misleading.
        if self._result.info.get('penalized'):
            self._standard_errors = np.full(p, np.nan, dtype=np.float64)
            return self._standard_errors

        df = self._result.params.df_residual
        rank = self._result.params.rank

        if df <= 0:
            self._standard_errors = np.full(p, np.nan, dtype=np.float64)
            return self._standard_errors

        has_qr = (self._result.info.get('R') is not None
                  and self._result.info.get('pivot') is not None)
        if rank >= p or not has_qr:
            # Full rank (or a GPU fit, whose float32 rank estimate is not
            # authoritative; vcov judges rank from the float64 Gram): the
            # diagonal of vcov, so that standard_errors == sqrt(diag(vcov)).
            from pystatistics.core.exceptions import SingularMatrixError
            try:
                self._standard_errors = np.sqrt(np.diag(self.vcov))
            except SingularMatrixError:
                self._standard_errors = np.full(p, np.nan, dtype=np.float64)
            return self._standard_errors

        # Rank-deficient (CPU pivoted QR): aliased coefficients get NaN, the
        # estimable ones their usual SE. vcov itself refuses this case.
        from pystatistics.regression._vcov import rank_deficient_standard_errors
        self._standard_errors = rank_deficient_standard_errors(
            self._result.info['R'], self._result.info['pivot'], rank,
            self.rss / df,
        )

        return self._standard_errors

    @property
    def t_values(self) -> NDArray[np.floating[Any]]:
        """t-statistics for coefficients."""
        if self._t_statistics is not None:
            return self._t_statistics

        se = self.standard_errors
        with np.errstate(divide='ignore', invalid='ignore'):
            t = self.coefficients / se
            t = np.where(np.isfinite(t), t, np.nan)
        self._t_statistics = t
        return self._t_statistics

    @property
    def p_values(self) -> NDArray[np.floating[Any]]:
        """Two-sided p-values for coefficient t-tests."""
        if self._p_values is not None:
            return self._p_values

        from scipy import stats

        t = self.t_values
        df = self.df_residual

        if df <= 0:
            self._p_values = np.full(len(t), np.nan, dtype=np.float64)
            return self._p_values

        pv = 2.0 * stats.t.sf(np.abs(t), df=df)
        self._p_values = np.where(np.isfinite(t), pv, np.nan)
        return self._p_values

    @property
    def conf_level(self) -> float:
        """Confidence level for ``conf_int`` (default 0.95)."""
        return self._conf_level

    @property
    def conf_int(self) -> NDArray[np.floating[Any]]:
        """Wald confidence intervals for the coefficients, shape (p, 2).

        ``coef ± t * se`` using the Student-t quantile at ``df_residual``
        (the finite-sample reference for OLS, matching R's ``confint.lm``).
        Penalized (ridge) fits have NaN standard errors, so their intervals
        are NaN — a biased estimator has no valid Wald interval.
        """
        from scipy import stats

        df = self.df_residual
        q = stats.t.ppf((1.0 + self._conf_level) / 2.0, df=df) if df > 0 else np.nan
        coef = self.coefficients
        se = self.standard_errors
        return np.column_stack([coef - q * se, coef + q * se])

    @property
    def rank(self) -> int:
        return self._result.params.rank

    @property
    def df_residual(self) -> int:
        return self._result.params.df_residual

    @property
    def info(self) -> dict[str, Any]:
        return self._result.info

    @property
    def timing(self) -> dict[str, float] | None:
        return self._result.timing

    @property
    def backend_name(self) -> str:
        return self._result.backend_name

    @property
    def warnings(self) -> tuple[str, ...]:
        return self._result.warnings

    def summary(self) -> Summary:
        """R-style summary: coefficient and residual tables, fit statistics.

        See :mod:`pystatistics.regression._summary` for the table layout.
        """
        from pystatistics.regression._summary import linear_summary
        return linear_summary(self)

    def __repr__(self) -> str:
        return (
            f"LinearSolution(n={self._design.n}, p={self._design.p}, "
            f"rank={self.rank}, r_squared={self.r_squared:.4f})"
        )
