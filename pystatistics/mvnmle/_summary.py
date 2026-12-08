"""
Summary of an MVN MLE fit.

``MVNSolution.summary()`` returns a :class:`~pystatistics.core.summary.Summary`
holding three tables and the fit statistics; its printed report is rendered
from those same tables, so the text and the numbers cannot drift apart.

Tables (``summary[name]``):

* ``"means"`` and ``"sds"`` -- one row per variable; columns ``estimate``,
  ``SE``, ``lower``, ``upper``.
* ``"correlations"`` -- one row per pair (``"a ~ b"``), every pair, largest
  ``|r|`` first; columns ``r``, ``SE``, ``lower``, ``upper``.

A fit that did not converge has no valid standard errors: its tables carry only
the estimate column and the report says why the inference columns are absent.

The report is sized to be read: by default it lists only the
``n_correlations`` largest correlations (the table always holds all pairs).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.exceptions import ValidationError
from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.mvnmle.solution import MVNSolution

_RULE = 78
_INFERENCE = ("SE", "lower", "upper")


def build_summary(sol: MVNSolution, n_correlations: int | None) -> Summary:
    """Tables, fit statistics and report. ``n_correlations=None`` prints all."""
    if n_correlations is not None and (
        isinstance(n_correlations, bool)
        or not isinstance(n_correlations, int) or n_correlations < 0
    ):
        raise ValidationError(
            f"n_correlations must be a non-negative int or None, got {n_correlations!r}"
        )
    tables = {"means": _variable_table(sol, "mean"),
              "sds": _variable_table(sol, "sd"),
              "correlations": _correlation_table(sol)}
    fit = _fit_statistics(sol)
    return Summary(_render(fit, tables, n_correlations, len(sol.warnings)),
                   tables, fit)


# --------------------------------------------------------------------- tables

def _variable_table(sol: MVNSolution, kind: str) -> SummaryTable:
    if kind == "mean":
        title, est = "Means", sol.muhat
    else:
        title, est = "Standard deviations", sol.standard_deviations
    if not sol.converged:
        return SummaryTable(title, sol.names, ("estimate",), est[:, None])
    if kind == "mean":
        se, ci = sol.standard_errors, sol.conf_int
    else:
        se, ci = sol.sd_standard_errors, sol.sd_conf_int
    return SummaryTable(title, sol.names, ("estimate", *_INFERENCE),
                        np.column_stack([est, se, ci]))


def _correlation_table(sol: MVNSolution) -> SummaryTable:
    names, corr = sol.names, sol.correlation_matrix
    ii, jj = np.tril_indices(len(names), -1)
    order = np.argsort(-np.abs(corr[ii, jj]), kind="stable")
    ii, jj = ii[order], jj[order]
    rows = tuple(f"{names[i]} ~ {names[j]}" for i, j in zip(ii, jj))
    r = corr[ii, jj]
    if not sol.converged:
        return SummaryTable("Correlations", rows, ("r",), r[:, None])
    se, ci = sol.correlation_standard_errors, sol.correlation_conf_int
    return SummaryTable("Correlations", rows, ("r", *_INFERENCE),
                        np.column_stack([r, se[ii, jj], ci[ii, jj]]))


def _fit_statistics(sol: MVNSolution) -> dict[str, Any]:
    from pystatistics.mvnmle._objectives._pattern_grouping import group_rows_by_pattern

    design = sol._design
    return {
        "n_observations": design.n,
        "n_variables": design.p,
        "n_patterns": len(group_rows_by_pattern(design.data)),
        "missing_rate": float(design.missing_rate),
        "loglik": float(sol.loglik),
        "aic": float(sol.aic),
        "bic": float(sol.bic),
        "converged": bool(sol.converged),
        "n_iter": int(sol.n_iter),
        "backend": sol.backend_name,
        "conf_level": sol.conf_level,
    }


# --------------------------------------------------------------------- report

def _decimals(se: float) -> int:
    """Decimal places that show a standard error to two significant digits."""
    if not np.isfinite(se) or se <= 0:
        return 4
    return int(np.clip(1 - np.floor(np.log10(se)), 0, 8))


def _grid(header: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(h), *(len(r[c]) for r in rows)) for c, h in enumerate(header)]
    def line(cells):
        rest = [cell.rjust(w) for cell, w in zip(cells[1:], widths[1:])]
        return "  ".join([cells[0].ljust(widths[0]), *rest])
    return [line(header), *(line(r) for r in rows)]


def _cells(row: np.ndarray, d: int) -> list[str]:
    """estimate[, SE, CI] at ``d`` decimals; an estimate alone gets 4 sig. digits."""
    if row.size == 1:
        return [f"{row[0]:.4g}"]
    return [f"{row[0]:.{d}f}", f"{row[1]:.{d}f}", f"[{row[2]:.{d}f}, {row[3]:.{d}f}]"]


def _render(fit: dict[str, Any], tables: dict[str, SummaryTable],
            n_correlations: int | None, n_warnings: int) -> str:
    converged = fit["converged"]
    level = f"{100 * fit['conf_level']:g}%"
    status = (f"yes ({fit['n_iter']} iterations)" if converged
              else f"NO ({fit['n_iter']} iterations; see .warnings)")
    lines = [
        "Multivariate normal maximum likelihood (incomplete data)",
        "=" * _RULE,
        f"Observations: {fit['n_observations']}   Variables: {fit['n_variables']}   "
        f"Patterns: {fit['n_patterns']}   Missing: {fit['missing_rate']:.1%}",
        f"Log-likelihood: {fit['loglik']:.2f}   AIC: {fit['aic']:.2f}   "
        f"BIC: {fit['bic']:.2f}",
        f"Converged: {status}   Backend: {fit['backend']}",
        "",
    ]

    means, sds = tables["means"], tables["sds"]
    header = (["variable", "mean", "SE", f"{level} CI", "sd", "SE", f"{level} CI"]
              if converged else ["variable", "mean", "sd"])
    rows = []
    for name, m, s in zip(means.rows, means.values, sds.values):
        dm = _decimals(m[1]) if converged else 4
        ds = _decimals(s[1]) if converged else 4
        rows.append([name, *_cells(m, dm), *_cells(s, ds)])
    lines += ["Means and standard deviations", "-" * _RULE, *_grid(header, rows), ""]

    corr = tables["correlations"]
    n_pairs = len(corr.rows)
    if n_pairs:
        shown = n_pairs if n_correlations is None else min(n_correlations, n_pairs)
        title = ("Correlations: 1 pair" if n_pairs == 1 else
                 f"Correlations: all {n_pairs} pairs, largest |r| first"
                 if shown == n_pairs else
                 f"Correlations: the {shown} largest |r| of {n_pairs} pairs "
                 f"(summary(n_correlations=None) lists all)")
        header = ["pair", "r", "SE", f"{level} CI"] if converged else ["pair", "r"]
        rows = [[name, *(_cells(v, 3) if converged else [f"{v[0]:.3f}"])]
                for name, v in zip(corr.rows[:shown], corr.values[:shown])]
        lines += [title, "-" * _RULE]
        lines += _grid(header, rows) if rows else ["(none requested)"]
        lines.append("")

    if converged:
        lines.append(f"Standard errors: observed information; {level} intervals "
                     f"(sd: log scale, r: Fisher z).")
    else:
        lines.append("Standard errors and intervals are omitted: the fit did not "
                     "converge.")
    if n_warnings:
        lines.append(f"Warnings: {n_warnings} (see .warnings)")
    return "\n".join(lines)
