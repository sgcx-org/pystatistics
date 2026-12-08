"""
Summary of a hypothesis test (R's ``print.htest``).

``HTestSolution.summary()`` returns a :class:`~pystatistics.core.summary.Summary`;
the printed report is rendered from the tables and fit statistics below, so the
text and the numbers cannot drift apart.

Tables (``summary[name]``), each present only when the test reports it:

* ``"parameter"`` -- one row per distribution parameter (``"df"``,
  ``"num df"``, ...); one column ``value``.
* ``"estimate"`` -- one row per point estimate (``"mean of x"``, ...); one
  column ``estimate``.

Fit statistics (``summary.fit``): ``method``, ``data_name``,
``statistic_name``, ``statistic`` (None for tests without one), ``p_value``,
``alternative``, ``null_name`` / ``null_value`` (the first hypothesised value,
None if absent), ``conf_level``, ``conf_lower`` / ``conf_upper`` (None if no
interval was computed).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.hypothesis.solution import HTestSolution

_ALTERNATIVE_TEXT = {
    "two-sided": "is not equal to",
    "less": "is less than",
    "greater": "is greater than",
}


def _column(title: str, mapping: dict[str, Any], column: str) -> SummaryTable:
    return SummaryTable(title, tuple(mapping), (column,),
                        np.array([float(v) for v in mapping.values()],
                                 dtype=np.float64).reshape(len(mapping), 1))


def htest_summary(sol: HTestSolution) -> Summary:
    p = sol._result.params
    tables: dict[str, SummaryTable] = {}
    if p.parameter is not None:
        tables["parameter"] = _column("Parameters", p.parameter, "value")
    if p.estimate is not None:
        tables["estimate"] = _column("Sample estimates", p.estimate, "estimate")

    null_name = null_value = None
    if p.null_value:
        null_name = str(next(iter(p.null_value)))
        null_value = float(next(iter(p.null_value.values())))
    conf_lower = conf_upper = None
    if p.conf_int is not None:
        conf_lower, conf_upper = (float(v) for v in p.conf_int)

    fit = {
        "method": p.method,
        "data_name": p.data_name,
        "statistic_name": p.statistic_name,
        "statistic": None if p.statistic is None else float(p.statistic),
        "p_value": float(p.p_value),
        "alternative": p.alternative,
        "null_name": null_name,
        "null_value": null_value,
        "conf_level": float(p.conf_level),
        "conf_lower": conf_lower,
        "conf_upper": conf_upper,
    }
    return Summary(_render(fit, tables), tables, fit)


def _render(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    lines = [f"\t{fit['method']}", "", f"data:  {fit['data_name']}"]

    parts = []
    if fit["statistic"] is not None:
        parts.append(f"{fit['statistic_name']} = {fit['statistic']:.5g}")
    if "parameter" in tables:
        for name, (val,) in zip(tables["parameter"].rows,
                                tables["parameter"].values):
            parts.append(f"{name} = {val:.5g}")
    parts.append(f"p-value = {_format_pvalue(fit['p_value'])}")
    lines.append(", ".join(parts))

    if fit["null_name"] is not None and fit["alternative"] in _ALTERNATIVE_TEXT:
        lines.append(
            f"alternative hypothesis: true {fit['null_name']} "
            f"{_ALTERNATIVE_TEXT[fit['alternative']]} {fit['null_value']:g}")

    if fit["conf_lower"] is not None:
        lines.append(f"{int(fit['conf_level'] * 100)} percent confidence interval:")
        lines.append(f" {_format_number(fit['conf_lower'])}  "
                     f"{_format_number(fit['conf_upper'])}")

    if "estimate" in tables:
        est = tables["estimate"]
        lines.append("sample estimates:")
        lines.append(" ".join(f"{n:>14s}" for n in est.rows))
        lines.append(" ".join(f"{v:14.7g}" for v in est.values[:, 0]))

    lines.append("")
    return "\n".join(lines)


def _format_pvalue(p: float) -> str:
    """Format p-value like R does."""
    if p < 2.2e-16:
        return "< 2.2e-16"
    if p < 0.001:
        return f"{p:.4e}"
    return f"{p:.4g}"


def _format_number(x: float) -> str:
    """Format a number, handling infinity."""
    if np.isinf(x):
        return "-Inf" if x < 0 else "Inf"
    return f"{x:.7g}"
