"""
Summaries of principal component and factor analyses.

``PCASolution.summary()`` and ``FactorSolution.summary()`` return a
:class:`~pystatistics.core.summary.Summary`; each printed report is rendered
from the tables and fit statistics below, so the text and the numbers cannot
drift apart.

Tables (``summary[name]``):

* ``"importance"`` (PCA) -- one row per component (``"PC1"``, ...); columns
  ``sdev``, ``explained_variance_ratio``, ``cumulative_variance_ratio``. (The
  report prints this table transposed, components across, as R does.)
* ``"loadings"`` (factor analysis) -- one row per variable; one column per
  factor (``"Factor1"``, ...) holding the full rotated loadings (the report
  blanks those below 0.1 in absolute value, as R does).
* ``"uniquenesses"`` (factor analysis) -- one row per variable; column
  ``uniquenesses``.
* ``"variance"`` (factor analysis) -- one row per factor; columns
  ``ss_loadings``, ``proportion_var``, ``cumulative_var``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.multivariate._common import FactorSolution, PCASolution


# ------------------------------------------------------------------------ PCA

def pca_summary(sol: PCASolution) -> Summary:
    # All quantities in the summary table are length-min(n, p), so a one-shot
    # D2H copy for tensor-backed results is cheap.
    r = sol.to_numpy()
    n_comp = len(r.sdev)
    columns = ("sdev", "explained_variance_ratio", "cumulative_variance_ratio")
    tables = {"importance": SummaryTable(
        "Importance of components", tuple(f"PC{i+1}" for i in range(n_comp)),
        columns,
        np.column_stack([np.asarray(r.sdev, dtype=float),
                         np.asarray(r.explained_variance_ratio, dtype=float),
                         np.asarray(r.cumulative_variance_ratio, dtype=float)])
        .reshape(n_comp, 3))}
    fit = {
        "n_observations": int(r.n_obs),
        "n_vars": int(r.n_vars),
        "n_components": int(n_comp),
        "scaled": r.scale is not None,
        "backend": sol.backend_name,
    }
    return Summary(_render_pca(tables), tables, fit)


def _render_pca(tables: dict[str, SummaryTable]) -> str:
    imp = tables["importance"]
    labels = imp.rows
    col_width = max(12, max(len(lab) for lab in labels) + 2)

    def _fmt_row(name: str, values: Any) -> str:
        return f"{name:<30s}" + "".join(f"{v:>{col_width}.6f}" for v in values)

    return "\n".join([
        "Importance of components:",
        " " * 30 + "".join(f"{lab:>{col_width}s}" for lab in labels),
        _fmt_row("Standard deviation", imp.column("sdev")),
        _fmt_row("Proportion of Variance", imp.column("explained_variance_ratio")),
        _fmt_row("Cumulative Proportion", imp.column("cumulative_variance_ratio")),
    ])


# ------------------------------------------------------------ factor analysis

def factor_summary(sol: FactorSolution) -> Summary:
    loadings = np.asarray(sol.loadings, dtype=float)
    p, m = loadings.shape
    names = tuple(sol.var_names) if sol.var_names else tuple(
        f"V{i+1}" for i in range(p))
    factor_labels = tuple(f"Factor{j+1}" for j in range(m))
    ss_loadings = np.sum(loadings ** 2, axis=0)
    prop_var = ss_loadings / p
    tables = {
        "loadings": SummaryTable("Loadings", names, factor_labels, loadings),
        "uniquenesses": SummaryTable(
            "Uniquenesses", names, ("uniquenesses",),
            np.asarray(sol.uniquenesses, dtype=float).reshape(p, 1)),
        "variance": SummaryTable(
            "Variance", factor_labels,
            ("ss_loadings", "proportion_var", "cumulative_var"),
            np.column_stack([ss_loadings, prop_var, np.cumsum(prop_var)])
            .reshape(m, 3)),
    }
    fit = {
        "method": str(sol.method),
        "rotation_method": str(sol.rotation_method),
        "n_factors": int(m),
        "n_observations": int(sol.n_obs),
        "n_vars": int(p),
        "statistic": None if sol.chi_sq is None else float(sol.chi_sq),
        "dof": int(sol.dof),
        "p_value": None if sol.p_value is None else float(sol.p_value),
        "converged": bool(sol.converged),
        "n_iter": int(sol.n_iter),
        "objective": float(sol.objective),
        "backend": sol.backend_name,
    }
    return Summary(_render_factor(fit, tables), tables, fit)


def _render_factor(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    load = tables["loadings"]
    names, m = load.rows, len(load.columns)
    name_width = max(len(n) for n in names) + 2
    col_width = 10

    lines = [
        f"Factor analysis with {m} factor(s), method: {fit['method']}",
        "",
        "Loadings:",
        " " * name_width + "".join(f"{fl:>{col_width}s}" for fl in load.columns)
        + f"{'Uniquenesses':>{col_width + 4}s}",
    ]
    # Loadings rows (suppress small values like R does)
    for name, row_vals, (uniq,) in zip(names, load.values,
                                       tables["uniquenesses"].values):
        row = f"{name:<{name_width}s}"
        for val in row_vals:
            row += " " * col_width if abs(val) < 0.1 else f"{val:>{col_width}.3f}"
        row += f"{uniq:>{col_width}.3f}"
        lines.append(row)

    var = tables["variance"]
    lines.append("")
    for label, col in (("SS loadings", "ss_loadings"),
                       ("Proportion Var", "proportion_var"),
                       ("Cumulative Var", "cumulative_var")):
        lines.append(f"{label:<{name_width}s}"
                     + "".join(f"{v:>{col_width}.3f}" for v in var.column(col)))

    if fit["statistic"] is not None:
        lines += [
            "",
            f"Test of the hypothesis that {m} factor(s) are sufficient.",
            f"The chi square statistic is {fit['statistic']:.2f} "
            f"on {fit['dof']} degree(s) of freedom.",
        ]
        if fit["p_value"] is not None:
            lines.append(f"The p-value is {fit['p_value']:.4g}")
    return "\n".join(lines)
