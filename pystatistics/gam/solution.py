"""
User-facing GAM solution with R-style summary output.

Wraps a :class:`Result[GAMParams]` and a list of :class:`SmoothInfo`
objects, exposing convenient properties and an ``mgcv``-style
``summary()`` method.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats as sp_stats

from pystatistics.core.result import Result, SolutionReprMixin
from pystatistics.core.summary import Summary
from pystatistics.gam._common import GAMParams, SmoothInfo


class GAMSolution(SolutionReprMixin):
    """User-facing GAM result with convenient properties and R-style output.

    Wraps a ``Result[GAMParams]`` and provides:

    * Coefficient access.
    * Smooth-term information (EDF, approximate significance tests).
    * R-style ``summary()`` matching ``mgcv::summary.gam()``.
    """

    __slots__ = ("_result", "_smooth_infos", "_names")

    def __init__(
        self,
        _result: Result[GAMParams],
        _smooth_infos: list[SmoothInfo],
        _names: list[str] | None = None,
    ) -> None:
        """Initialise the solution wrapper.

        Args:
            _result: The generic ``Result`` envelope carrying ``GAMParams``.
            _smooth_infos: One ``SmoothInfo`` per smooth term.
            _names: Optional names for parametric coefficients.
        """
        self._result = _result
        self._smooth_infos = _smooth_infos
        self._names = _names

    # ------------------------------------------------------------------
    # Properties delegating to GAMParams
    # ------------------------------------------------------------------

    @property
    def params(self) -> GAMParams:
        """The underlying frozen parameter payload."""
        return self._result.params

    @property
    def coefficients(self) -> NDArray:
        """Full coefficient vector (parametric + basis)."""
        return self._result.params.coefficients

    @property
    def fitted_values(self) -> NDArray:
        """Response-scale predictions."""
        return self._result.params.fitted_values

    @property
    def residuals(self) -> NDArray:
        """Working residuals (y - mu_hat)."""
        return self._result.params.residuals

    @property
    def edf(self) -> NDArray:
        """Effective degrees of freedom per smooth term."""
        return self._result.params.edf

    @property
    def total_edf(self) -> float:
        """Total effective degrees of freedom."""
        return self._result.params.total_edf

    @property
    def smooth_terms(self) -> list[SmoothInfo]:
        """Information about each smooth term."""
        return list(self._smooth_infos)

    @property
    def deviance(self) -> float:
        """Model deviance."""
        return self._result.params.deviance

    @property
    def null_deviance(self) -> float:
        """Null-model deviance."""
        return self._result.params.null_deviance

    @property
    def deviance_explained(self) -> float:
        """Proportion of null deviance explained: ``1 - dev / null_dev``."""
        if self.null_deviance == 0.0:
            return 0.0
        return 1.0 - self.deviance / self.null_deviance

    @property
    def aic(self) -> float:
        """Akaike information criterion."""
        return self._result.params.aic

    @property
    def gcv(self) -> float:
        """GCV score."""
        return self._result.params.gcv

    @property
    def scale(self) -> float:
        """Estimated dispersion parameter."""
        return self._result.params.scale

    @property
    def theta(self) -> float | None:
        """Negative-binomial dispersion ``theta`` (``mgcv::getTheta``).

        The estimated theta for a ``family='nb'`` fit, the supplied value for a
        fixed ``NegativeBinomial(theta=...)`` family, or ``None`` for every
        other family. Larger theta means less overdispersion (theta -> inf
        recovers Poisson).
        """
        return self._result.params.theta

    @property
    def ubre(self) -> float:
        """UBRE / scaled-AIC score (the criterion mgcv's GCV.Cp minimises
        for known-scale families)."""
        return self._result.params.ubre

    @property
    def lambdas(self) -> NDArray:
        """Selected (or user-fixed) smoothing parameters, one per smooth.

        Reported in the same penalty scaling mgcv reports ``sp`` in; divide
        by ``params.s_scales`` for function-space units.
        """
        return self._result.params.lambdas

    @property
    def covariance(self) -> NDArray:
        """Bayesian posterior covariance of the coefficients (mgcv ``Vp``),
        as stored: coordinates dropped for rank deficiency carry zero rows and
        columns. Prefer ``vcov``, the library-wide accessor, which refuses a
        rank-deficient fit instead.
        """
        return self._result.params.covariance

    @property
    def vcov(self) -> NDArray:
        """Covariance matrix of ALL coefficients: the Bayesian posterior
        covariance ``Vp = scale * (X'WX + S_lambda)^{-1}``.

        This is mgcv's default ``vcov(gam)`` (``Vp``), not the frequentist
        ``Ve`` (``vcov(gam, freq = TRUE)``): it is the covariance behind
        ``standard_errors``, ``conf_int`` and the summary's parametric table,
        and its intervals have close to nominal across-the-function coverage
        (Wood 2017, sec. 6.10). Smoothing parameters are treated as fixed
        (mgcv's ``Vp``, not the corrected ``Vc``). Shape (p, p) over the
        parametric block and every smooth's basis coefficients, ordered as
        ``parameter_names``, with ``standard_errors == sqrt(diag(vcov))``.

        Raises ``SingularMatrixError`` when the penalized fit dropped
        coordinates for rank deficiency.
        """
        p = len(self._result.params.coefficients)
        rank = self._result.info.get("rank", p)
        if rank < p:
            from pystatistics.core.exceptions import SingularMatrixError
            raise SingularMatrixError(
                f"vcov is not defined: the penalized GAM fit is rank deficient "
                f"(rank {rank} < {p} coefficients). Reduce the basis dimension "
                "or remove the redundant terms and refit.",
                matrix_name="X'WX + S_lambda", rank=int(rank), expected_rank=p,
            )
        return self._result.params.covariance

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Labels of every coefficient: the row/column order of ``vcov`` and
        ``standard_errors``.

        The parametric labels (the keys of ``coef``) followed by each smooth's
        basis coefficients, labelled as mgcv does: ``s(x).1``, ``s(x).2``, ...
        """
        p = len(self._result.params.coefficients)
        labels: list[str | None] = [None] * p
        param = list(self.coef)
        labels[:len(param)] = param
        for info in self._smooth_infos:
            start, end = info.coef_indices
            for j in range(start, end):
                labels[j] = f"{info.term_name}.{j - start + 1}"
        missing = [i for i, lab in enumerate(labels) if lab is None]
        if missing:
            raise RuntimeError(
                f"internal: coefficients {missing} are not covered by the "
                "parametric block or any smooth"
            )
        return tuple(labels)  # type: ignore[arg-type]

    @property
    def standard_errors(self) -> NDArray:
        """Standard errors for ALL coefficients (posterior, mgcv-style).

        Covers the full coefficient vector (parametric block + smooth-basis
        coefficients), taken from the diagonal of the Bayesian posterior
        covariance. For the parametric-only slice see ``coef`` / ``conf_int``.
        """
        return np.sqrt(np.maximum(
            np.diag(self._result.params.covariance), 0.0,
        ))

    @property
    def coef(self) -> dict[str, float]:
        """Parametric coefficients as a name-to-value dict.

        Covers only the parametric block (intercept plus any linear terms)
        that drives ``summary()``'s parametric-coefficient table; smooth-basis
        coefficients are excluded. Names come from the model's parametric
        names, falling back to ``B[i]`` when the block is unnamed.
        """
        p = self._result.params
        n_param = (
            self._smooth_infos[0].coef_indices[0]
            if self._smooth_infos else len(p.coefficients)
        )
        names = (
            list(self._names) if self._names
            else [f"B[{i}]" for i in range(n_param)]
        )
        return dict(zip(names, (float(c) for c in p.coefficients[:n_param])))

    @property
    def conf_int(self) -> NDArray:
        """95% Wald confidence intervals for the PARAMETRIC coefficients.

        Shape ``(n_param, 2)``: ``beta ± q * SE(beta)`` using the same
        quantile ``summary()`` uses — the normal quantile for known-scale
        families and the t quantile (residual df) for estimated-scale
        families. Smooth-basis coefficients are excluded; smooth terms are
        reported via ``summary()``'s approximate-significance table.
        """
        p = self._result.params
        n_param = (
            self._smooth_infos[0].coef_indices[0]
            if self._smooth_infos else len(p.coefficients)
        )
        conf_level = 0.95
        if p.dispersion_fixed:
            q = float(sp_stats.norm.ppf((1.0 + conf_level) / 2.0))
        else:
            resid_df = max(p.n_obs - p.total_edf, 1.0)
            q = float(sp_stats.t.ppf((1.0 + conf_level) / 2.0, resid_df))
        coef = p.coefficients[:n_param]
        se = np.array([self._param_se(i) for i in range(n_param)])
        return np.column_stack([coef - q * se, coef + q * se])

    @property
    def backend_name(self) -> str:
        """Backend identifier (GAM is CPU-only)."""
        return self._result.backend_name

    @property
    def reml_score(self) -> float | None:
        """Laplace REML criterion (``None`` unless ``method='REML'``)."""
        return self._result.params.reml_score

    @property
    def converged(self) -> bool:
        """Whether the P-IRLS algorithm converged."""
        return self._result.params.converged

    @property
    def outer_converged(self) -> bool:
        """Whether the smoothing-parameter search converged off-boundary."""
        return self._result.params.outer_converged

    @property
    def n_iter(self) -> int:
        """Number of P-IRLS iterations executed."""
        return self._result.params.n_iter

    # ------------------------------------------------------------------
    # R-squared (adjusted)
    # ------------------------------------------------------------------

    @property
    def r_squared_adj(self) -> float:
        """Adjusted R-squared based on deviance explained.

        Matches the formula used by ``mgcv``::

            R_adj = 1 - (deviance / df_resid) / (null_deviance / df_null)
        """
        n = self._result.params.n_obs
        df_resid = max(n - self.total_edf, 1.0)
        df_null = max(n - 1.0, 1.0)
        if self.null_deviance == 0.0:
            return 0.0
        return 1.0 - (self.deviance / df_resid) / (self.null_deviance / df_null)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> Summary:
        """R-style summary matching ``summary(gam(...))``.

        Includes the family and link, the parametric coefficient table, the
        approximate significance tests for each smooth term, and adjusted
        R-squared, deviance explained, the selection criterion and scale.

        Returns:
            A :class:`~pystatistics.core.summary.Summary`; see
            :mod:`pystatistics.gam._summary` for its tables.
        """
        from pystatistics.gam._summary import build_summary
        return build_summary(self)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _param_se(self, idx: int) -> float:
        """Standard error for the *idx*-th coefficient.

        From the stored Bayesian posterior covariance
        ``V_beta = scale * (X'WX + sum lam*S)^{-1}`` (mgcv's ``Vp``) —
        the same quantity ``summary.gam`` uses for its parametric table.
        """
        v = float(self._result.params.covariance[idx, idx])
        return float(np.sqrt(v)) if v > 0.0 else 0.0

    def __repr__(self) -> str:
        p = self._result.params
        n_smooth = len(self._smooth_infos)
        return (
            f"GAMSolution(family={p.family_name!r}, "
            f"n_smooths={n_smooth}, "
            f"deviance_explained={self.deviance_explained:.1%})"
        )
