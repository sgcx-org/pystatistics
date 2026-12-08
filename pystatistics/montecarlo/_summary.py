"""
Summaries of bootstrap and permutation-test results.

``BootstrapSolution.summary()`` and ``PermutationSolution.summary()`` return a
:class:`~pystatistics.core.summary.Summary`; each printed report is rendered
from the tables and fit statistics below, so the text and the numbers cannot
drift apart.

Tables (``summary[name]``):

* ``"statistics"`` (BootstrapSolution) -- one row per statistic (``"t1*"``,
  ``"t2*"``, ...); columns ``original`` (``t0``), ``bias``, ``SE``.
* ``"ci_<type>"`` (BootstrapSolution, after ``boot_ci``) -- one table per
  interval type in ``conf_int`` (``"ci_percentile"``, ``"ci_bca"``, ...), in
  the order computed; rows as in ``"statistics"``, columns ``lower``,
  ``upper``.

Fit statistics include ``method``, ``n_resamples``, ``conf_level`` and
``has_conf_int`` (whether ``boot_ci`` intervals are attached).

PermutationSolution has no tables: its numbers are all scalars in ``fit``
(``observed_stat``, ``p_value``, ``n_resamples``, ``alternative``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.montecarlo.solution import (
        BootstrapSolution,
        PermutationSolution,
    )

_BOOT_TITLES = {
    "ordinary": "ORDINARY NONPARAMETRIC BOOTSTRAP",
    "balanced": "BALANCED BOOTSTRAP",
    "parametric": "PARAMETRIC BOOTSTRAP",
}


def bootstrap_summary(sol: BootstrapSolution) -> Summary:
    k = len(sol.t0)
    labels = tuple(f"t{i+1}*" for i in range(k))
    tables = {
        "statistics": SummaryTable(
            "Bootstrap Statistics", labels, ("original", "bias", "SE"),
            np.column_stack([sol.t0, sol.bias, sol.standard_errors])
            .astype(np.float64).reshape(k, 3)),
    }
    for ci_type, ci_vals in (sol.conf_int or {}).items():
        tables[f"ci_{ci_type}"] = SummaryTable(
            f"{ci_type} CI", labels, ("lower", "upper"),
            np.asarray(ci_vals, dtype=np.float64)[:k, :2])
    fit = {
        "method": sol.method,
        "n_resamples": int(sol.n_resamples),
        "conf_level": (None if sol.conf_level is None
                       else float(sol.conf_level)),
        "has_conf_int": sol.conf_int is not None,
        "backend": sol.backend_name,
    }
    return Summary(_render_bootstrap(fit, tables), tables, fit)


def _render_bootstrap(fit: dict[str, Any],
                      tables: dict[str, SummaryTable]) -> str:
    stats = tables["statistics"]
    lines = [
        f"\n{_BOOT_TITLES.get(fit['method'], 'BOOTSTRAP')}\n",
        f"Call: boot(data, statistic, n_resamples={fit['n_resamples']}, "
        f"method=\"{fit['method']}\")",
        "",
        "Bootstrap Statistics :",
        f"{'':>8s} {'original':>14s} {'bias':>14s} {'std. error':>14s}",
    ]
    for label, (t0, bias, se) in zip(stats.rows, stats.values):
        lines.append(f"{label:>8s} {t0:14.5f} {bias:14.5f} {se:14.5f}")

    if fit["has_conf_int"]:
        lines.append("")
        conf_pct = int((fit["conf_level"] or 0.95) * 100)
        for name, table in tables.items():
            if not name.startswith("ci_"):
                continue
            lines.append(f"{conf_pct}% {name[3:]} CI:")
            for label, (lo, hi) in zip(table.rows, table.values):
                lines.append(f"  {label}: ({lo:.5f}, {hi:.5f})")
    return "\n".join(lines)


def permutation_summary(sol: PermutationSolution) -> Summary:
    fit = {
        "observed_stat": float(sol.observed_stat),
        "p_value": float(sol.p_value),
        "n_resamples": int(sol.n_resamples),
        "alternative": sol.alternative,
        "backend": sol.backend_name,
    }
    lines = [
        "\nPERMUTATION TEST",
        "",
        f"Number of permutations: {fit['n_resamples']}",
        f"Observed statistic: {fit['observed_stat']:.6g}",
        f"p-value ({fit['alternative']}): {fit['p_value']:.4g}",
        "",
    ]
    return Summary("\n".join(lines), {}, fit)
