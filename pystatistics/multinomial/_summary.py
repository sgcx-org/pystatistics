"""
Summary of a multinomial logistic regression fit.

``MultinomialSolution.summary()`` returns a
:class:`~pystatistics.core.summary.Summary`; its printed report (in the style
of R's ``summary.multinom``) is rendered from the table and fit statistics
below, so the text and the numbers cannot drift apart.

Tables (``summary[name]``):

* ``"coefficients"`` -- one row per (non-reference class, feature) pair,
  labelled ``"class:feature"``, class-major (all features of the first class,
  then the next); columns ``estimate``, ``SE``, ``z_value``, ``p_value``.
  The report prints every column but ``p_value``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.multinomial.solution import MultinomialSolution


def build_summary(sol: MultinomialSolution) -> Summary:
    params = sol._result.params
    classes = tuple(params.class_names)
    features = tuple(params.feature_names)
    n_nonref = params.n_classes - 1
    rows = tuple(f"{classes[j]}:{f}" for j in range(n_nonref) for f in features)
    values = np.column_stack([
        np.asarray(m, dtype=float)[:n_nonref].reshape(-1)
        for m in (params.coefficient_matrix, sol.standard_errors,
                  sol.z_values, sol.p_values)
    ]).reshape(len(rows), 4)
    tables = {"coefficients": SummaryTable(
        "Coefficients", rows, ("estimate", "SE", "z_value", "p_value"), values)}
    fit = {
        "n_observations": int(params.n_obs),
        "n_classes": int(params.n_classes),
        "reference": str(classes[-1]),
        "deviance": float(params.deviance),
        "aic": float(params.aic),
        "loglik": float(params.log_likelihood),
        "converged": bool(params.converged),
        "n_iter": int(params.n_iter),
        "backend": sol.backend_name,
    }
    return Summary(_render(fit, tables, classes[:n_nonref], features),
                   tables, fit)


def _render(fit: dict[str, Any], tables: dict[str, SummaryTable],
            classes: tuple[str, ...], features: tuple[str, ...]) -> str:
    lines = ["Multinomial Logistic Regression", "", "Coefficients:"]
    values = tables["coefficients"].values
    p = len(features)
    for j, cls_name in enumerate(classes):
        lines.append(f'  class "{cls_name}" (vs reference "{fit["reference"]}"):')
        lines.append(f"  {'':>15s} {'Value':>12s} {'Std. Error':>12s} "
                     f"{'z value':>12s}")
        for feat_name, (coef, se, z, _) in zip(features,
                                                values[j * p:(j + 1) * p]):
            lines.append(f"  {feat_name:>15s} {coef:>12.4f} "
                         f"{se:>12.4f} {z:>12.4f}")
        lines.append("")
    lines.append(f"Residual Deviance: {fit['deviance']:.2f}")
    lines.append(f"AIC: {fit['aic']:.2f}")
    return "\n".join(lines)
