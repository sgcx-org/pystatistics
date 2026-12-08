"""
Printed report for an MVN MLE fit.

The report is sized to be read, not to dump the model: a header with the fit
diagnostics, one row per variable (mean and standard deviation with standard
errors and confidence intervals), and the correlations as labelled pairs —
by default only the ``n_correlations`` largest in absolute value, since the
full p x p matrix stops fitting on a page beyond a handful of variables. The
full arrays stay available on the solution (``correlation_matrix``,
``correlation_conf_int``, ``vcov``).

A fit that did not converge has no valid standard errors; its report shows the
estimates and says why the inference columns are absent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pystatistics.core.exceptions import ValidationError

if TYPE_CHECKING:
    from pystatistics.mvnmle.solution import MVNSolution

_RULE = 78


def _fmt(x: float) -> str:
    """Compact number when there is no standard error to set the precision."""
    return f"{x:.4g}"


def _decimals(se: float) -> int:
    """Decimal places that show a standard error to two significant digits."""
    if not np.isfinite(se) or se <= 0:
        return 4
    return int(np.clip(1 - np.floor(np.log10(se)), 0, 8))


def _fixed(x: float, d: int) -> str:
    return f"{x:.{d}f}"


def _interval(lo: float, hi: float, d: int) -> str:
    return f"[{_fixed(lo, d)}, {_fixed(hi, d)}]"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(h), *(len(r[c]) for r in rows)) for c, h in enumerate(header)]
    def line(cells):
        first = cells[0].ljust(widths[0])
        rest = [cell.rjust(w) for cell, w in zip(cells[1:], widths[1:])]
        return "  ".join([first, *rest])
    return [line(header), *(line(r) for r in rows)]


def format_summary(sol: MVNSolution, n_correlations: int | None) -> str:
    """Build the report text. ``n_correlations=None`` lists every pair."""
    if n_correlations is not None and (
        not isinstance(n_correlations, int) or n_correlations < 0
    ):
        raise ValidationError(
            f"n_correlations must be a non-negative int or None, got {n_correlations!r}"
        )
    from pystatistics.mvnmle._objectives._pattern_grouping import group_rows_by_pattern

    design = sol._design
    names = sol.names
    p = design.p
    level = f"{100 * sol.conf_level:g}%"
    n_patterns = len(group_rows_by_pattern(design.data))
    status = (f"yes ({sol.n_iter} iterations)" if sol.converged
              else f"NO ({sol.n_iter} iterations; see .warnings)")

    lines = [
        "Multivariate normal maximum likelihood (incomplete data)",
        "=" * _RULE,
        f"Observations: {design.n}   Variables: {p}   Patterns: {n_patterns}   "
        f"Missing: {design.missing_rate:.1%}",
        f"Log-likelihood: {sol.loglik:.2f}   AIC: {sol.aic:.2f}   BIC: {sol.bic:.2f}",
        f"Converged: {status}   Backend: {sol.backend_name}",
        "",
    ]

    mu, sd = sol.muhat, sol.standard_deviations
    if sol.converged:
        mu_se, mu_ci = sol.standard_errors, sol.conf_int
        sd_se, sd_ci = sol.sd_standard_errors, sol.sd_conf_int
        header = ["variable", "mean", "SE", f"{level} CI", "sd", "SE", f"{level} CI"]
        rows = []
        for j in range(p):
            dm, ds = _decimals(mu_se[j]), _decimals(sd_se[j])
            rows.append([names[j], _fixed(mu[j], dm), _fixed(mu_se[j], dm),
                         _interval(*mu_ci[j], dm), _fixed(sd[j], ds),
                         _fixed(sd_se[j], ds), _interval(*sd_ci[j], ds)])
    else:
        header = ["variable", "mean", "sd"]
        rows = [[names[j], _fmt(mu[j]), _fmt(sd[j])] for j in range(p)]
    lines += ["Means and standard deviations", "-" * _RULE, *_table(header, rows), ""]

    ii, jj = np.tril_indices(p, -1)
    n_pairs = ii.size
    if n_pairs:
        corr = sol.correlation_matrix
        order = np.argsort(-np.abs(corr[ii, jj]), kind="stable")
        shown = order if n_correlations is None else order[:n_correlations]
        title = (f"Correlations: all {n_pairs} pairs, largest |r| first"
                 if shown.size == n_pairs else
                 f"Correlations: the {shown.size} largest |r| of {n_pairs} pairs "
                 f"(summary(n_correlations=None) lists all)")
        if sol.converged:
            r_se, r_ci = sol.correlation_standard_errors, sol.correlation_conf_int
            header = ["pair", "r", "SE", f"{level} CI"]
            rows = [[f"{names[ii[k]]} ~ {names[jj[k]]}", f"{corr[ii[k], jj[k]]:.3f}",
                     f"{r_se[ii[k], jj[k]]:.3f}",
                     _interval(*r_ci[ii[k], jj[k]], 3)] for k in shown]
        else:
            header = ["pair", "r"]
            rows = [[f"{names[ii[k]]} ~ {names[jj[k]]}", f"{corr[ii[k], jj[k]]:.3f}"]
                    for k in shown]
        lines += [title, "-" * _RULE]
        lines += _table(header, rows) if rows else ["(none requested)"]
        lines.append("")

    if not sol.converged:
        lines.append("Standard errors and intervals are omitted: the fit did not "
                     "converge.")
    if sol.converged:
        lines.append(f"Standard errors: observed information; {level} intervals "
                     f"(sd: log scale, r: Fisher z).")
    if sol.warnings:
        lines.append(f"Warnings: {len(sol.warnings)} (see .warnings)")
    return "\n".join(lines)
