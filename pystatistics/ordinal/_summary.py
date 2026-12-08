"""
Summary of an ordinal (proportional-odds) regression fit.

``OrdinalSolution.summary()`` returns a
:class:`~pystatistics.core.summary.Summary`; its printed report (R's
``print.summary.polr`` style) is rendered from the tables and fit statistics
below, so the text and the numbers cannot drift apart.

Tables (``summary[name]``):

* ``"coefficients"`` -- one row per slope coefficient; columns ``estimate``,
  ``SE``, ``z_value``, ``p_value`` (the report prints all but ``p_value``).
  Empty (0 rows) for a thresholds-only model.
* ``"thresholds"`` -- one row per threshold (``"low|medium"``); columns
  ``estimate``, ``SE``, ``z_value``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.ordinal.solution import OrdinalSolution


def build_summary(sol: OrdinalSolution) -> Summary:
    from pystatistics.ordinal.solution import _threshold_labels

    p = sol._result.params
    n_thresh = p.n_levels - 1
    n_coef = len(sol._names)
    tables = {
        "coefficients": SummaryTable(
            "Coefficients", tuple(sol._names),
            ("estimate", "SE", "z_value", "p_value"),
            np.column_stack([
                np.asarray(a, dtype=float)[:n_coef]
                for a in (p.coefficients, sol.standard_errors, sol.z_values,
                          sol.p_values)
            ]).reshape(n_coef, 4)),
        "thresholds": SummaryTable(
            "Intercepts", tuple(_threshold_labels(sol._level_names))[:n_thresh],
            ("estimate", "SE", "z_value"),
            np.column_stack([
                np.asarray(a, dtype=float)[:n_thresh]
                for a in (p.thresholds, sol.threshold_standard_errors,
                          sol.threshold_z_values)
            ]).reshape(n_thresh, 3)),
    }
    fit = {
        "link": str(p.link),
        "n_observations": int(p.n_obs),
        "n_levels": int(p.n_levels),
        "deviance": float(p.deviance),
        "aic": float(p.aic),
        "loglik": float(p.log_likelihood),
        "converged": bool(p.converged),
        "n_iter": int(p.n_iter),
        "backend": sol.backend_name,
    }
    return Summary(_render(fit, tables), tables, fit)


def _render(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    lines = ["Coefficients:"]
    coef = tables["coefficients"]
    if coef.rows:
        lines.append(_format_coef_table(coef.rows, coef.values[:, :3]))
    lines += ["", "Intercepts:"]
    thresh = tables["thresholds"]
    if thresh.rows:
        lines.append(_format_coef_table(thresh.rows, thresh.values))
    lines += ["",
              f"Residual Deviance: {fit['deviance']:.2f}",
              f"AIC: {fit['aic']:.2f}"]
    return "\n".join(lines)


def _format_coef_table(names: tuple[str, ...], values: Any) -> str:
    """Aligned ``Value / Std. Error / z value`` table, one line per name."""
    header = ("", "Value", "Std. Error", "z value")
    formatted = [(name, *(f"{v:.4f}" for v in row))
                 for name, row in zip(names, values)]
    widths = [max([len(h)] + [len(r[c]) for r in formatted])
              for c, h in enumerate(header)]
    lines = ["  ".join(h.rjust(w) for h, w in zip(header, widths))]
    for name, *nums in formatted:
        lines.append("  ".join([name.ljust(widths[0])]
                               + [s.rjust(w) for s, w in zip(nums, widths[1:])]))
    return "\n".join(lines)
