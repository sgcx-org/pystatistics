"""
Cox proportional hazards solution wrapper.

CoxSolution wraps a Result[CoxParams] and exposes user-friendly properties
with an R-style summary() method mirroring coxph() output.
"""

from __future__ import annotations

from pystatistics.core.result import Result, SolutionReprMixin
from pystatistics.core.summary import Summary
from pystatistics.survival._common import CoxParams


class CoxSolution(SolutionReprMixin):
    """Cox proportional hazards solution.

    Properties mirror R's coxph() output.
    """

    __slots__ = ('_result', '_names', '_design')

    def __init__(self, _result: Result[CoxParams], _names: tuple[str, ...] | None = None,
                 _design=None) -> None:
        self._result = _result
        self._names = _names
        # The fitted SurvivalDesign, retained for post-fit diagnostics that
        # need the data (cox_zph). Same pattern as GLMSolution._design.
        self._design = _design

    @property
    def coefficients(self):
        return self._result.params.coefficients

    @property
    def coef(self) -> dict[str, float]:
        """Named coefficient mapping (like R's coef())."""
        return dict(zip(self.parameter_names, self.coefficients.tolist()))

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Coefficient labels: the keys of ``coef``, and the row/column order
        of ``vcov`` and ``standard_errors``. ``x{i}`` when no names were given.
        """
        if self._names:
            return tuple(self._names)
        return tuple(f"x{i}" for i in range(len(self.coefficients)))

    @property
    def hr(self) -> dict[str, float]:
        """Named hazard ratio mapping (exp(coef))."""
        names = self._names or tuple(f"x{i}" for i in range(len(self.hazard_ratios)))
        return dict(zip(names, self.hazard_ratios.tolist()))

    @property
    def hazard_ratios(self):
        return self._result.params.hazard_ratios

    @property
    def standard_errors(self):
        return self._result.params.standard_errors

    @property
    def z_values(self):
        return self._result.params.z_values

    @property
    def p_values(self):
        return self._result.params.p_values

    @property
    def loglik(self):
        return self._result.params.loglik

    @property
    def concordance(self) -> float:
        return self._result.params.concordance

    @property
    def n_events(self) -> int:
        return self._result.params.n_events

    @property
    def n_observations(self) -> int:
        return self._result.params.n_observations

    @property
    def n_iter(self) -> int:
        return self._result.params.n_iter

    @property
    def converged(self) -> bool:
        return self._result.params.converged

    @property
    def ties(self) -> str:
        return self._result.params.ties

    @property
    def conf_level(self) -> float:
        """Confidence level for ``conf_int`` (default 0.95)."""
        return self._result.params.conf_level

    @property
    def n_strata(self) -> int:
        """Number of strata (1 for an unstratified fit)."""
        return self._result.params.n_strata

    @property
    def robust(self) -> bool:
        """Whether ``standard_errors`` are the sandwich (robust) estimator."""
        return self._result.params.robust

    @property
    def naive_standard_errors(self):
        """Model-based SEs when ``robust`` — else the same as
        ``standard_errors``."""
        naive = self._result.params.naive_standard_errors
        return naive if naive is not None else self.standard_errors

    @property
    def vcov(self):
        """Covariance matrix of the coefficients, shape (p, p).

        The inverse observed information of the partial likelihood — or, when
        ``robust`` (or ``cluster=``), the Lin-Wei sandwich estimate — ordered
        as ``parameter_names``, with ``standard_errors == sqrt(diag(vcov))``.
        Matches R's ``vcov(coxph)``, which is likewise the robust covariance
        for a robust fit (see ``naive_vcov`` for the model-based one).

        Raises ``SingularMatrixError`` when there is no usable covariance: no
        events, or a singular information matrix.
        """
        return self._checked(self._result.params.vcov)

    @property
    def naive_vcov(self):
        """Model-based covariance (inverse information) when ``robust`` — else
        the same as ``vcov``. R's ``coxph(...)$naive.var``."""
        if not self.robust:
            return self.vcov
        return self._checked(self._result.params.naive_vcov)

    def _checked(self, cov):
        if cov is None:
            from pystatistics.core.exceptions import SingularMatrixError
            p = len(self.coefficients)
            why = ("the fit has no events" if self.n_events == 0
                   else "the information matrix is singular")
            raise SingularMatrixError(
                f"vcov is not defined: {why}. Check for covariates that are "
                "constant or collinear within the risk sets.",
                matrix_name="information", expected_rank=p,
            )
        return cov

    @property
    def conf_int(self):
        """Wald confidence intervals for the coefficients, shape (p, 2).

        ``coef ± z * se`` on the coefficient (log-hazard-ratio) scale, where
        ``z`` is the normal quantile for ``conf_level`` (Cox inference is
        asymptotic-normal). ``exp(conf_int)`` gives hazard-ratio intervals.
        """
        import numpy as np
        from scipy import stats

        z = stats.norm.ppf((1.0 + self.conf_level) / 2.0)
        coef = self.coefficients
        se = self.standard_errors
        return np.column_stack([coef - z * se, coef + z * se])

    @property
    def backend_name(self) -> str:
        return self._result.backend_name

    @property
    def timing(self):
        return self._result.timing

    @property
    def warnings(self) -> tuple[str, ...]:
        return self._result.warnings

    def summary(self) -> Summary:
        """R-style summary of Cox PH fit. (see ``pystatistics.survival._summary``)."""
        from pystatistics.survival._summary import cox_summary
        return cox_summary(self)

    def __repr__(self) -> str:
        return (
            f"CoxSolution(n={self.n_observations}, "
            f"events={self.n_events}, "
            f"concordance={self.concordance:.4f})"
        )
