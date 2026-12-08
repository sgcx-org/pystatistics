"""
MVN MLE solution types.

Contains the parameter payload and user-facing solution wrapper.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Any, TYPE_CHECKING
import numpy as np
from numpy.typing import NDArray

from pystatistics.core.result import Result, SolutionReprMixin
from pystatistics.core.summary import Summary

if TYPE_CHECKING:
    from pystatistics.mvnmle.design import MVNDesign


@dataclass(frozen=True)
class MVNParams:
    """
    Parameter payload for MVN MLE.

    Immutable data computed by backends.
    """
    muhat: NDArray[np.floating[Any]]
    sigmahat: NDArray[np.floating[Any]]
    loglik: float
    n_iter: int
    converged: bool
    gradient_norm: float | None = None


@dataclass
class MVNSolution(SolutionReprMixin):
    """
    User-facing MVN MLE results.

    Wraps the backend Result and provides convenient accessors
    for all MVN estimation outputs.

    Inference (``vcov``, the ``*standard_errors`` and ``*conf_int``
    accessors) is based on the observed information of the observed-data
    likelihood, computed exactly in float64 on the CPU from the data and the
    estimates, whatever backend produced the fit. It is computed on first use
    and cached. It requires a converged fit.
    """
    _result: Result[MVNParams]
    _design: 'MVNDesign'
    _conf_level: float = 0.95

    @property
    def muhat(self) -> NDArray[np.floating[Any]]:
        """Estimated mean vector."""
        return self._result.params.muhat

    @property
    def sigmahat(self) -> NDArray[np.floating[Any]]:
        """Estimated covariance matrix."""
        return self._result.params.sigmahat

    @property
    def names(self) -> tuple[str, ...]:
        """Variable names, one per column (``x0, x1, ...`` when unnamed)."""
        return self._design.names

    @property
    def loglik(self) -> float:
        """Log-likelihood at the estimated parameters."""
        return self._result.params.loglik

    @property
    def converged(self) -> bool:
        """Whether the optimization converged."""
        return self._result.params.converged

    @property
    def n_iter(self) -> int:
        """Number of iterations."""
        return self._result.params.n_iter

    @property
    def gradient_norm(self) -> float | None:
        """Final gradient norm, if available."""
        return self._result.params.gradient_norm

    @property
    def correlation_matrix(self) -> NDArray[np.floating[Any]]:
        """Correlation matrix derived from estimated covariance."""
        sigma = self.sigmahat
        d = np.sqrt(np.diag(sigma))
        d = np.where(d > 0, d, 1.0)
        corr = sigma / np.outer(d, d)
        np.fill_diagonal(corr, 1.0)
        return corr

    @property
    def standard_deviations(self) -> NDArray[np.floating[Any]]:
        """Standard deviations from estimated covariance."""
        return np.sqrt(np.diag(self.sigmahat))

    @property
    def aic(self) -> float:
        """Akaike Information Criterion."""
        p = self._design.p
        n_params = p + p * (p + 1) // 2
        return -2 * self.loglik + 2 * n_params

    @property
    def bic(self) -> float:
        """Bayesian Information Criterion."""
        p = self._design.p
        n = self._design.n
        n_params = p + p * (p + 1) // 2
        return -2 * self.loglik + n_params * np.log(n)

    # -- Inference -----------------------------------------------------------

    @cached_property
    def vcov(self) -> NDArray[np.floating[Any]]:
        """Asymptotic covariance of the estimates, the inverse observed information.

        Ordered as ``parameter_names``: the p means, then the covariance
        entries sigma_ij (i >= j) row by row through the lower triangle.
        Raises ``ConvergenceError`` for a non-converged fit and
        ``NumericalError`` if the information is not positive definite.
        """
        from pystatistics.core.exceptions import ConvergenceError
        from pystatistics.mvnmle._inference import invert_information
        from pystatistics.mvnmle._information import observed_information

        if not self.converged:
            raise ConvergenceError(
                "Standard errors need a converged fit: the observed information "
                "is only a valid basis for inference at the maximum. Refit with "
                "a larger max_iter (see this result's .warnings).",
                iterations=self.n_iter,
                reason='not_converged',
            )
        info = observed_information(self._design.data, self.muhat, self.sigmahat)
        return invert_information(info)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Labels of the rows/columns of ``vcov`` (``mean[a]``, ``var[a]``, ``cov[a,b]``)."""
        from pystatistics.mvnmle._information import parameter_labels
        return parameter_labels(self.names)

    @property
    def conf_level(self) -> float:
        """Confidence level of the ``*conf_int`` accessors (default 0.95)."""
        return self._conf_level

    @property
    def standard_errors(self) -> NDArray[np.floating[Any]]:
        """Standard errors of the estimated means, shape (p,)."""
        from pystatistics.mvnmle._inference import mean_standard_errors
        return mean_standard_errors(self.vcov, self._design.p)

    @property
    def covariance_standard_errors(self) -> NDArray[np.floating[Any]]:
        """Standard errors of the covariance entries, shape (p, p)."""
        from pystatistics.mvnmle._inference import covariance_standard_errors
        return covariance_standard_errors(self.vcov, self._design.p)

    @property
    def sd_standard_errors(self) -> NDArray[np.floating[Any]]:
        """Standard errors of the standard deviations (delta method), shape (p,)."""
        from pystatistics.mvnmle._inference import sd_standard_errors
        return sd_standard_errors(self.sigmahat, self.vcov)

    @property
    def correlation_standard_errors(self) -> NDArray[np.floating[Any]]:
        """Standard errors of the correlations (delta method), shape (p, p)."""
        from pystatistics.mvnmle._inference import correlation_standard_errors
        return correlation_standard_errors(self.sigmahat, self.vcov)

    @property
    def conf_int(self) -> NDArray[np.floating[Any]]:
        """Wald confidence intervals for the means, shape (p, 2)."""
        from pystatistics.mvnmle._inference import wald_interval, z_quantile
        return wald_interval(self.muhat, self.standard_errors, z_quantile(self._conf_level))

    @property
    def covariance_conf_int(self) -> NDArray[np.floating[Any]]:
        """Wald confidence intervals for the covariance entries, shape (p, p, 2)."""
        from pystatistics.mvnmle._inference import wald_interval, z_quantile
        return wald_interval(self.sigmahat, self.covariance_standard_errors,
                             z_quantile(self._conf_level))

    @property
    def sd_conf_int(self) -> NDArray[np.floating[Any]]:
        """Confidence intervals for the standard deviations (log scale), shape (p, 2)."""
        from pystatistics.mvnmle._inference import sd_interval, z_quantile
        return sd_interval(self.standard_deviations, self.sd_standard_errors,
                           z_quantile(self._conf_level))

    @property
    def correlation_conf_int(self) -> NDArray[np.floating[Any]]:
        """Confidence intervals for the correlations (Fisher z), shape (p, p, 2)."""
        from pystatistics.mvnmle._inference import correlation_interval, z_quantile
        return correlation_interval(self.correlation_matrix,
                                    self.correlation_standard_errors,
                                    z_quantile(self._conf_level))

    @property
    def info(self) -> dict[str, Any]:
        """Backend metadata."""
        return self._result.info

    @property
    def timing(self) -> dict[str, float] | None:
        """Execution timing breakdown."""
        return self._result.timing

    @property
    def backend_name(self) -> str:
        """Name of the backend that produced this result."""
        return self._result.backend_name

    @property
    def warnings(self) -> tuple[str, ...]:
        """Non-fatal warnings from computation."""
        return self._result.warnings

    def summary(self, n_correlations: int | None = 10) -> Summary:
        """Fit summary: tables of estimates and a printed report.

        Returns a :class:`~pystatistics.core.summary.Summary`. Printing it
        shows the report: fit diagnostics, means and standard deviations with
        standard errors and ``conf_level`` intervals, and the
        ``n_correlations`` largest correlations in absolute value (``None``
        prints all). The numbers are available without parsing the text:
        ``summary["means"]``, ``summary["sds"]`` and ``summary["correlations"]``
        are :class:`~pystatistics.core.summary.SummaryTable` objects (the
        correlation table always holds every pair), and ``summary.fit`` holds
        the scalar fit statistics.
        """
        from pystatistics.mvnmle._summary import build_summary
        return build_summary(self, n_correlations)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'names': list(self.names),
            'muhat': self.muhat.tolist(),
            'sigmahat': self.sigmahat.tolist(),
            'loglik': self.loglik,
            'converged': self.converged,
            'n_iter': self.n_iter,
            'n': self._design.n,
            'p': self._design.p,
            'missing_rate': self._design.missing_rate,
            'backend': self.backend_name,
        }

    def __repr__(self) -> str:
        return (
            f"MVNSolution(n={self._design.n}, p={self._design.p}, "
            f"converged={self.converged}, loglik={self.loglik:.4f})"
        )
