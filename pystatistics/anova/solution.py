"""
User-facing ANOVA solution types.

Each solution wraps a Result[Params] and provides convenient accessors,
formatted summary output (matching R conventions), and the ANOVA table.
"""

from dataclasses import dataclass
from typing import Any

from pystatistics.core.result import Result, SolutionReprMixin
from pystatistics.core.summary import Summary
from pystatistics.anova._common import (
    AnovaParams,
    AnovaRMParams,
    AnovaTableRow,
    AnovaRMTableRow,
    LeveneParams,
    PostHocParams,
    PostHocComparison,
    SphericitySummary,
)


# =====================================================================
# AnovaSolution  (one-way, factorial, ANCOVA)
# =====================================================================


@dataclass
class AnovaSolution(SolutionReprMixin):
    """
    User-facing result for between-subjects ANOVA.

    Produced by anova_oneway() and anova().
    """
    _result: Result[AnovaParams]

    @property
    def table(self) -> tuple[AnovaTableRow, ...]:
        """ANOVA table (list of rows: term, df, SS, MS, F, p)."""
        return self._result.params.table

    @property
    def ss_type(self) -> int:
        return self._result.params.ss_type

    @property
    def n_obs(self) -> int:
        return self._result.params.n_obs

    @property
    def grand_mean(self) -> float:
        return self._result.params.grand_mean

    @property
    def residual_df(self) -> int:
        return self._result.params.residual_df

    @property
    def residual_ss(self) -> float:
        return self._result.params.residual_ss

    @property
    def residual_ms(self) -> float:
        return self._result.params.residual_ms

    @property
    def eta_squared(self) -> dict[str, float]:
        return self._result.params.eta_squared

    @property
    def partial_eta_squared(self) -> dict[str, float]:
        return self._result.params.partial_eta_squared

    @property
    def omega_squared(self) -> dict[str, float]:
        """Omega-squared effect size per term (less biased than eta^2).

        ``omega^2 = (SS_term - df_term * MS_error) / (SS_total + MS_error)``,
        matching R's ``effectsize::omega_squared``.
        """
        return self._result.params.omega_squared

    @property
    def partial_omega_squared(self) -> dict[str, float]:
        """Partial omega-squared effect size per term.

        ``(SS_term - df_term * MS_error) / (SS_term + (N - df_term) * MS_error)``.
        For a one-way design this coincides with :attr:`omega_squared`.
        """
        return self._result.params.partial_omega_squared

    @property
    def group_means(self) -> dict[str, dict[str, float]]:
        return self._result.params.group_means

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
        """Generate R-style ANOVA summary table."""
        from pystatistics.anova._summary import anova_summary
        return anova_summary(self)

    def __repr__(self) -> str:
        terms = [row.term for row in self.table if row.term != 'Residuals']
        return (
            f"AnovaSolution(type={self.ss_type}, n={self.n_obs}, "
            f"terms={terms})"
        )


# =====================================================================
# AnovaRMSolution  (repeated measures)
# =====================================================================


@dataclass
class AnovaRMSolution(SolutionReprMixin):
    """
    User-facing result for repeated-measures ANOVA.

    Produced by anova_rm().
    """
    _result: Result[AnovaRMParams]

    @property
    def table(self) -> tuple[AnovaRMTableRow, ...]:
        return self._result.params.table

    @property
    def n_subjects(self) -> int:
        return self._result.params.n_subjects

    @property
    def n_obs(self) -> int:
        return self._result.params.n_obs

    @property
    def sphericity(self) -> tuple[SphericitySummary, ...]:
        return self._result.params.sphericity

    @property
    def correction(self) -> str:
        return self._result.params.correction

    @property
    def eta_squared(self) -> dict[str, float]:
        return self._result.params.eta_squared

    @property
    def partial_eta_squared(self) -> dict[str, float]:
        return self._result.params.partial_eta_squared

    @property
    def info(self) -> dict[str, Any]:
        return self._result.info

    @property
    def timing(self) -> dict[str, float] | None:
        return self._result.timing

    @property
    def warnings(self) -> tuple[str, ...]:
        return self._result.warnings

    def summary(self) -> Summary:
        """Generate R-style repeated-measures ANOVA summary."""
        from pystatistics.anova._summary import anova_rm_summary
        return anova_rm_summary(self)

    def __repr__(self) -> str:
        return (
            f"AnovaRMSolution(n_subjects={self.n_subjects}, "
            f"n_obs={self.n_obs}, correction={self.correction!r})"
        )


# =====================================================================
# LeveneSolution
# =====================================================================


@dataclass
class LeveneSolution(SolutionReprMixin):
    """
    User-facing result for Levene's test.

    Produced by levene_test().
    """
    _result: Result[LeveneParams]

    @property
    def f_value(self) -> float:
        return self._result.params.f_value

    @property
    def p_value(self) -> float:
        return self._result.params.p_value

    @property
    def df_between(self) -> int:
        return self._result.params.df_between

    @property
    def df_within(self) -> int:
        return self._result.params.df_within

    @property
    def location(self) -> str:
        return self._result.params.center

    @property
    def group_vars(self) -> dict[str, float]:
        return self._result.params.group_vars

    def summary(self) -> Summary:
        """Levene / Brown-Forsythe test summary."""
        from pystatistics.anova._summary import levene_summary
        return levene_summary(self)

    def __repr__(self) -> str:
        return (
            f"LeveneSolution(F={self.f_value:.4f}, "
            f"p={self.p_value:.4e}, location={self.location!r})"
        )


# =====================================================================
# PostHocSolution
# =====================================================================


@dataclass
class PostHocSolution(SolutionReprMixin):
    """
    User-facing result for post-hoc comparisons.

    Produced by anova_posthoc().
    """
    _result: Result[PostHocParams]

    @property
    def method(self) -> str:
        return self._result.params.method

    @property
    def comparisons(self) -> tuple[PostHocComparison, ...]:
        return self._result.params.comparisons

    @property
    def conf_level(self) -> float:
        return self._result.params.conf_level

    @property
    def factor(self) -> str:
        return self._result.params.factor

    def summary(self) -> Summary:
        """Post-hoc comparison table."""
        from pystatistics.anova._summary import posthoc_summary
        return posthoc_summary(self)

    def __repr__(self) -> str:
        return (
            f"PostHocSolution(method={self.method!r}, "
            f"n_comparisons={len(self.comparisons)})"
        )
