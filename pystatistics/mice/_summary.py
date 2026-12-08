"""
Summaries of a MICE run and of pooled (Rubin's rules) inference.

``MICESolution.summary()`` and ``PooledSolution.summary()`` return a
:class:`~pystatistics.core.summary.Summary`; each printed report is rendered
from the tables and fit statistics below, so the text and the numbers cannot
drift apart.

Tables (``summary[name]``):

* ``"imputed"`` (MICESolution) -- one row per imputed column (its name);
  column ``n_missing``. The per-column method names are strings and appear
  only in the report (``MICEDesign.method_for`` gives them programmatically).
* ``"estimates"`` (PooledSolution) -- one row per pooled quantity (``"0"``,
  ``"1"``, ...); columns ``estimate``, ``SE``, ``df`` (Barnard-Rubin),
  ``lower``, ``upper`` (the ``conf_level`` interval), ``fmi``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.mice.pooling import PooledSolution
    from pystatistics.mice.solution import MICESolution

_RULE = 60


# --------------------------------------------------------------------- MICE

def mice_summary(sol: MICESolution) -> Summary:
    design = sol._design
    cols = tuple(sol.incomplete_columns)
    tables = {
        "imputed": SummaryTable(
            "Imputed columns", tuple(design.col_names[j] for j in cols),
            ("n_missing",),
            np.array([[np.count_nonzero(design.missing_mask[:, j])]
                      for j in cols], dtype=np.float64).reshape(len(cols), 1)),
    }
    fit = {
        "n_observations": int(design.n),
        "n_variables": int(design.p),
        "missing_rate": float(design.missing_rate),
        "n_imputations": int(sol.n_imputations),
        "max_iter": int(sol.max_iter),
        "backend": sol.backend_name,
        "time_seconds": (float(sol.timing.get("total_seconds", 0))
                         if sol.timing else None),
    }
    methods = tuple(design.method_for(j) for j in cols)
    return Summary(_render_mice(fit, tables, methods), tables, fit)


def _render_mice(fit: dict[str, Any], tables: dict[str, SummaryTable],
                 methods: tuple[str, ...]) -> str:
    lines = [
        "MICE: Multiple Imputation by Chained Equations",
        "=" * _RULE,
        f"Observations: {fit['n_observations']}",
        f"Variables: {fit['n_variables']}",
        f"Missing rate: {fit['missing_rate']:.1%}",
        f"Imputations: {fit['n_imputations']}",
        f"Iterations: {fit['max_iter']}",
        f"Backend: {fit['backend']}",
        "",
        "Imputed columns (method):",
        "-" * _RULE,
    ]
    imputed = tables["imputed"]
    for name, (n_mis,), method in zip(imputed.rows, imputed.values, methods):
        lines.append(f"  {name}: {int(n_mis)} missing, method={method!r}")
    lines.append("-" * _RULE)
    if fit["time_seconds"] is not None:
        lines.append(f"Time: {fit['time_seconds']:.4f}s")
    return "\n".join(lines)


# ------------------------------------------------------------------ pooling

def pooled_summary(sol: PooledSolution) -> Summary:
    columns = [np.atleast_1d(x).astype(np.float64)
               for x in (sol.estimate, sol.standard_errors, sol.df,
                         sol.ci_lower, sol.ci_upper, sol.fmi)]
    k = len(columns[0])
    tables = {
        "estimates": SummaryTable(
            "Pooled estimates", tuple(str(i) for i in range(k)),
            ("estimate", "SE", "df", "lower", "upper", "fmi"),
            np.column_stack(columns)),
    }
    fit = {
        "n_imputations": int(sol.n_imputations),
        "conf_level": float(sol.conf_level),
    }
    return Summary(_render_pooled(fit, tables), tables, fit)


def _render_pooled(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    conf = round(fit["conf_level"] * 100)
    lines = [
        "Pooled estimates (Rubin's rules)",
        "=" * 64,
        f"Imputations: {fit['n_imputations']}",
        "",
        f"{'':>4}{'estimate':>12}{'se':>12}{'df':>9}"
        f"{f'{conf}% CI':>24}{'fmi':>8}",
    ]
    estimates = tables["estimates"]
    for label, (est, se, df, lo, hi, fmi) in zip(estimates.rows, estimates.values):
        ci = f"[{lo:.4g}, {hi:.4g}]"
        lines.append(f"{label:>4}{est:>12.4g}{se:>12.4g}{df:>9.1f}"
                     f"{ci:>24}{fmi:>8.3f}")
    return "\n".join(lines)
