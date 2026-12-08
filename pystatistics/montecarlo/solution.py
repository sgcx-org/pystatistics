"""
Solution wrappers for Monte Carlo results.

BootstrapSolution and PermutationSolution wrap Result[P] and provide
convenient accessors and R-style summary output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from pystatistics.core.result import Result, SolutionReprMixin
from pystatistics.core.summary import Summary
from pystatistics.montecarlo._common import BootParams, PermutationParams

if TYPE_CHECKING:
    from pystatistics.montecarlo.design import BootstrapDesign, PermutationDesign


@dataclass
class BootstrapSolution(SolutionReprMixin):
    """
    User-facing bootstrap results.

    Matches R's boot object output: t0, t, bias, SE, plus CI if computed.
    summary() produces R's print.boot format.
    """
    _result: Result[BootParams]
    _design: 'BootstrapDesign'

    # --- Core boot fields ---

    @property
    def t0(self) -> NDArray[np.floating[Any]]:
        """Observed statistic(s) on original data, shape (k,)."""
        return self._result.params.t0

    @property
    def t(self) -> NDArray[np.floating[Any]]:
        """Bootstrap replicates, shape (n_resamples, k)."""
        return self._result.params.t

    @property
    def n_resamples(self) -> int:
        """Number of bootstrap replicates."""
        return self._result.params.n_resamples

    @property
    def bias(self) -> NDArray[np.floating[Any]]:
        """Bootstrap bias estimate: mean(t) - t0, shape (k,)."""
        return self._result.params.bias

    @property
    def standard_errors(self) -> NDArray[np.floating[Any]]:
        """Bootstrap standard error: sd(t), shape (k,)."""
        return self._result.params.standard_errors

    @property
    def conf_int(self) -> dict[str, NDArray] | None:
        """Confidence intervals keyed by type, or None if not computed."""
        return self._result.params.conf_int

    @property
    def conf_level(self) -> float | None:
        """Confidence level used for CI computation."""
        return self._result.params.conf_level

    # --- Metadata ---

    @property
    def data(self) -> NDArray:
        """Original data."""
        return self._design.data

    @property
    def method(self) -> str:
        """Bootstrap method used."""
        return self._design.method

    @property
    def seed(self) -> int | None:
        """Random seed used."""
        return self._design.seed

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

    # --- Display ---

    def summary(self) -> Summary:
        """R-style print.boot output."""
        from pystatistics.montecarlo._summary import bootstrap_summary
        return bootstrap_summary(self)

    def __repr__(self) -> str:
        k = len(self.t0)
        return (
            f"BootstrapSolution(n_resamples={self.n_resamples}, k={k}, "
            f"method={self.method!r}, backend={self.backend_name!r})"
        )


@dataclass
class PermutationSolution(SolutionReprMixin):
    """
    User-facing permutation test results.

    Provides observed statistic, permutation distribution, and p-value.
    """
    _result: Result[PermutationParams]
    _design: 'PermutationDesign'

    # --- Core fields ---

    @property
    def observed_stat(self) -> float:
        """Test statistic on original (unpermuted) data."""
        return self._result.params.observed_stat

    @property
    def perm_stats(self) -> NDArray[np.floating[Any]]:
        """Permutation distribution, shape (R,)."""
        return self._result.params.perm_stats

    @property
    def p_value(self) -> float:
        """Permutation p-value with Phipson-Smyth correction."""
        return self._result.params.p_value

    @property
    def n_resamples(self) -> int:
        """Number of permutations."""
        return self._result.params.n_resamples

    @property
    def alternative(self) -> str:
        """Alternative hypothesis direction."""
        return self._result.params.alternative

    # --- Metadata ---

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

    # --- Display ---

    def summary(self) -> Summary:
        """Permutation test summary."""
        from pystatistics.montecarlo._summary import permutation_summary
        return permutation_summary(self)

    def __repr__(self) -> str:
        return (
            f"PermutationSolution(n_resamples={self.n_resamples}, "
            f"observed={self.observed_stat:.4g}, "
            f"p_value={self.p_value:.4g})"
        )
