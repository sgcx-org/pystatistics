"""
GLM parameter payload and solution.

GLMParams: immutable data computed by GLM backends (IRLS).
GLMSolution: user-facing results with R-style summary.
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
class GLMParams:
    """
    Parameter payload for GLM (IRLS).

    This is the immutable data computed by GLM backends.
    """
    coefficients: NDArray[np.floating[Any]]
    fitted_values: NDArray[np.floating[Any]]        # mu (response scale)
    linear_predictor: NDArray[np.floating[Any]]      # eta (link scale)
    residuals_working: NDArray[np.floating[Any]]
    residuals_deviance: NDArray[np.floating[Any]]
    residuals_pearson: NDArray[np.floating[Any]]
    residuals_response: NDArray[np.floating[Any]]    # y - mu
    deviance: float
    null_deviance: float
    aic: float
    dispersion: float
    rank: int
    df_residual: int
    df_null: int
    n_iter: int
    converged: bool
    family_name: str
    link_name: str
    # Number of parameters counted by the information criteria (AIC/BIC). None ⇒
    # use ``rank`` (the usual case). Set above ``rank`` when the fit estimates
    # parameters beyond the coefficients that should be penalized by AIC/BIC but
    # NOT counted in ``rank``/``df_residual`` — e.g. the dispersion θ of an
    # auto-estimated negative binomial (matching R's MASS::glm.nb).
    ic_param_count: int | None = None


@dataclass
class GLMSolution(SolutionReprMixin):
    """
    User-facing GLM results.

    Wraps the backend Result and provides convenient accessors for
    all GLM-specific outputs including deviance, AIC, and multiple
    residual types.
    """
    _result: Result[GLMParams]
    _design: 'Design'

    # Optional variable names (set by fit() via names= kwarg)
    _names: tuple[str, ...] | None = None

    # Confidence level for conf_int (set by fit() via conf_level= kwarg).
    _conf_level: float = 0.95

    # Cached computations
    _standard_errors: NDArray[np.floating[Any]] | None = None
    _test_statistics: NDArray[np.floating[Any]] | None = None
    _p_values: NDArray[np.floating[Any]] | None = None
    _vcov: NDArray[np.floating[Any]] | None = None

    @property
    def coefficients(self) -> NDArray[np.floating[Any]]:
        return self._result.params.coefficients

    @property
    def coef(self) -> dict[str, float]:
        """Named coefficient mapping (like R's coef() or statsmodels .params)."""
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
        """Covariance matrix of the coefficients, ``dispersion * (X'WX)^{-1}``.

        ``W`` holds the final IRLS working weights and ``dispersion`` is the
        value reported by ``.dispersion`` (1 for binomial and Poisson, the
        Pearson estimate for Gaussian, Gamma and inverse Gaussian). Shape
        (p, p), ordered as ``parameter_names``, and
        ``standard_errors == sqrt(diag(vcov))``. Matches R's ``vcov(glm)``.

        Raises ``SingularMatrixError`` for a rank-deficient fit (R would
        return NA rows for the aliased coefficients) and ``ValidationError``
        for a penalized (ridge) fit.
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
            model="GLM",
        )
        R = info.get('R')
        pivot = info.get('pivot')
        if R is not None and pivot is not None:
            return vcov_from_qr(R, pivot, self.dispersion)
        # GPU backends store X'WX in place of a QR factor.
        XtWX = info.get('XtWX')
        if XtWX is None:
            from pystatistics.core.exceptions import NumericalError
            raise NumericalError(
                "vcov is not available: this fit carries neither a QR factor "
                "nor X'WX."
            )
        return vcov_from_gram(XtWX, self.dispersion)

    @property
    def fitted_values(self) -> NDArray[np.floating[Any]]:
        """Fitted values on the response scale (mu)."""
        return self._result.params.fitted_values

    @property
    def linear_predictor(self) -> NDArray[np.floating[Any]]:
        """Linear predictor eta = X @ beta."""
        return self._result.params.linear_predictor

    @property
    def residuals_deviance(self) -> NDArray[np.floating[Any]]:
        """Deviance residuals (signed)."""
        return self._result.params.residuals_deviance

    @property
    def residuals_pearson(self) -> NDArray[np.floating[Any]]:
        """Pearson residuals: (y - mu) / sqrt(V(mu))."""
        return self._result.params.residuals_pearson

    @property
    def residuals_working(self) -> NDArray[np.floating[Any]]:
        """Working residuals from the final IRLS iteration."""
        return self._result.params.residuals_working

    @property
    def residuals_response(self) -> NDArray[np.floating[Any]]:
        """Response residuals: y - mu."""
        return self._result.params.residuals_response

    @property
    def hat_values(self) -> NDArray[np.floating[Any]]:
        """Leverage (hat-matrix diagonal) of the weighted fit.

        ``h_i = w_i x_i' (X'WX)^{-1} x_i`` with the final IRLS working weights
        ``w``. Matches R's ``hatvalues.glm`` / ``influence(glm)$hat``.
        """
        hat = self._result.info.get('hat')
        if hat is None:
            return np.full(self._design.n, np.nan, dtype=np.float64)
        return np.asarray(hat)

    @property
    def cooks_distance(self) -> NDArray[np.floating[Any]]:
        """Cook's distance per observation.

        ``D_i = r_{P,i}^2 h_i / ((1 - h_i)^2 phi p)`` with Pearson residuals
        ``r_P``, leverage ``h``, dispersion ``phi`` and rank ``p``. Matches R's
        ``cooks.distance.glm``.
        """
        h = self.hat_values
        rp = self.residuals_pearson
        phi = self.dispersion
        p = self.rank
        with np.errstate(divide='ignore', invalid='ignore'):
            d = rp ** 2 * h / ((1.0 - h) ** 2 * phi * p)
        return np.where(np.isfinite(d), d, np.nan)

    @property
    def residuals_standardized(self) -> NDArray[np.floating[Any]]:
        """Standardized (internally studentized) deviance residuals.

        ``r_{D,i} / sqrt(phi (1 - h_i))`` — R's ``rstandard.glm`` default
        (``type='deviance'``).
        """
        h = self.hat_values
        rd = self.residuals_deviance
        phi = self.dispersion
        with np.errstate(divide='ignore', invalid='ignore'):
            r = rd / np.sqrt(phi * (1.0 - h))
        return np.where(np.isfinite(r), r, np.nan)

    @property
    def deviance(self) -> float:
        """Residual deviance."""
        return self._result.params.deviance

    @property
    def null_deviance(self) -> float:
        """Null deviance (intercept-only model)."""
        return self._result.params.null_deviance

    @property
    def aic(self) -> float:
        """Akaike Information Criterion."""
        return self._result.params.aic

    @property
    def bic(self) -> float:
        """Bayesian Information Criterion.

        Derives −2·logL from the AIC using the same parameter count the AIC was
        built with (``ic_param_count`` — the coefficients in ``rank`` plus any
        ML-estimated dispersion the AIC penalized: σ² for Gaussian, the shape for
        Gamma, θ for an auto-estimated negative binomial), then re-penalizes with
        ``log(n)``. Falls back to ``rank`` only for the legacy case where
        ``ic_param_count`` was not recorded.
        """
        k = self._result.params.ic_param_count
        if k is None:
            k = self.rank
        return self.aic - 2.0 * k + k * np.log(self._design.n)

    @property
    def dispersion(self) -> float:
        """Dispersion parameter.

        Fixed at 1.0 for Binomial and Poisson. Estimated from data for Gaussian.
        """
        return self._result.params.dispersion

    @property
    def rank(self) -> int:
        return self._result.params.rank

    @property
    def df_residual(self) -> int:
        return self._result.params.df_residual

    @property
    def df_null(self) -> int:
        return self._result.params.df_null

    @property
    def converged(self) -> bool:
        return self._result.params.converged

    @property
    def n_iter(self) -> int:
        return self._result.params.n_iter

    @property
    def family_name(self) -> str:
        return self._result.params.family_name

    @property
    def link_name(self) -> str:
        return self._result.params.link_name

    @property
    def standard_errors(self) -> NDArray[np.floating[Any]]:
        """Standard errors of the coefficients.

        For a full-rank fit, exactly ``sqrt(diag(vcov))`` (see ``vcov``). For a
        rank-deficient CPU fit the aliased coefficients get NaN and the
        estimable ones their usual SE. NaN throughout for a penalized (ridge)
        fit or a numerically singular ``X'WX``.
        """
        if self._standard_errors is not None:
            return self._standard_errors

        p = len(self.coefficients)
        info = self._result.info
        if (self.rank < p and not info.get('penalized')
                and info.get('R') is not None and info.get('pivot') is not None):
            from pystatistics.regression._vcov import (
                rank_deficient_standard_errors,
            )
            self._standard_errors = rank_deficient_standard_errors(
                info['R'], info['pivot'], self.rank, self.dispersion,
            )
            return self._standard_errors

        from pystatistics.core.exceptions import PyStatisticsError
        try:
            self._standard_errors = np.sqrt(np.diag(self.vcov))
        except PyStatisticsError:
            self._standard_errors = np.full(p, np.nan, dtype=np.float64)
        return self._standard_errors

    @property
    def _uses_z_test(self) -> bool:
        """Whether to use z-test (fixed dispersion) or t-test (estimated)."""
        return self._result.params.family_name in ('binomial', 'poisson')

    @property
    def z_values(self) -> NDArray[np.floating[Any]]:
        """Wald test statistics (z for fixed dispersion, t for estimated)."""
        if self._test_statistics is not None:
            return self._test_statistics

        se = self.standard_errors
        with np.errstate(divide='ignore', invalid='ignore'):
            stat = self.coefficients / se
            stat = np.where(np.isfinite(stat), stat, np.nan)
        self._test_statistics = stat
        return self._test_statistics

    @property
    def p_values(self) -> NDArray[np.floating[Any]]:
        """Two-sided p-values.

        Uses z-distribution for Binomial/Poisson (fixed dispersion=1).
        Uses t-distribution for Gaussian (estimated dispersion).
        """
        if self._p_values is not None:
            return self._p_values

        from scipy import stats as sp_stats

        stat = self.z_values

        if self._uses_z_test:
            pv = 2.0 * sp_stats.norm.sf(np.abs(stat))
        else:
            df = self.df_residual
            if df <= 0:
                pv = np.full(len(stat), np.nan, dtype=np.float64)
            else:
                pv = 2.0 * sp_stats.t.sf(np.abs(stat), df=df)

        self._p_values = np.where(np.isfinite(stat), pv, np.nan)
        return self._p_values

    @property
    def conf_level(self) -> float:
        """Confidence level for ``conf_int`` (default 0.95)."""
        return self._conf_level

    @property
    def conf_int(self) -> NDArray[np.floating[Any]]:
        """Wald confidence intervals for the coefficients, shape (p, 2).

        ``coef ± q * se`` on the link scale, matching the reference distribution
        used for the p-values: the normal quantile for fixed-dispersion families
        (binomial/Poisson), the Student-t quantile at ``df_residual`` for
        estimated-dispersion families (Gaussian/Gamma). ``exp(conf_int)`` gives
        odds/rate-ratio intervals for log-link families.
        """
        from scipy import stats as sp_stats

        if self._uses_z_test:
            q = sp_stats.norm.ppf((1.0 + self._conf_level) / 2.0)
        else:
            df = self.df_residual
            q = (sp_stats.t.ppf((1.0 + self._conf_level) / 2.0, df=df)
                 if df > 0 else np.nan)
        coef = self.coefficients
        se = self.standard_errors
        return np.column_stack([coef - q * se, coef + q * se])

    def profile_conf_int(
        self, conf_level: float | None = None,
    ) -> NDArray[np.floating[Any]]:
        """Profile-likelihood confidence intervals, shape (p, 2).

        The GLM analogue of R's ``confint(glm)`` (profile deviance), as opposed to
        the Wald intervals in :attr:`conf_int`. More accurate than Wald when the
        log-likelihood is asymmetric in a coefficient. ``conf_level`` defaults to
        this solution's level.
        """
        from pystatistics.regression._profile import profile_conf_int
        level = self._conf_level if conf_level is None else conf_level
        return profile_conf_int(self, level)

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
        """R-style GLM summary: coefficient table and fit statistics.

        See :mod:`pystatistics.regression._summary` for the table layout.
        """
        from pystatistics.regression._summary import glm_summary
        return glm_summary(self)

    def __repr__(self) -> str:
        return (
            f"GLMSolution(family={self.family_name!r}, "
            f"n={self._design.n}, p={self._design.p}, "
            f"deviance={self.deviance:.4f}, converged={self.converged})"
        )
