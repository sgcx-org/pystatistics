"""
Summary of descriptive statistics.

``DescriptiveSolution.summary()`` returns a
:class:`~pystatistics.core.summary.Summary`; the printed report is rendered
from the tables below, so the text and the numbers cannot drift apart.

Tables (``summary[name]``), rows are the data columns (``V1``, ``V2``, ...
when the design has no names):

* ``"summary"`` -- when the six-number summary was computed (``summary()``,
  ``describe()``); columns ``min``, ``1Q``, ``median``, ``mean``, ``3Q``,
  ``max`` (R's Min., 1st Qu., Median, Mean, 3rd Qu., Max.).
* ``"statistics"`` -- otherwise, when means were computed; columns ``mean``
  and, if computed, ``sd`` and ``variance``.

A solution with neither has no tables and an empty report.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.descriptive.solution import DescriptiveSolution

_SIX = ("min", "1Q", "median", "mean", "3Q", "max")
_SIX_LABELS = ("Min.", "1st Qu.", "Median", "Mean", "3rd Qu.", "Max.")
_STAT_LABELS = {"mean": "mean", "sd": "sd", "variance": "var"}


def descriptive_summary(sol: DescriptiveSolution) -> Summary:
    tables: dict[str, SummaryTable] = {}
    if sol.summary_table is not None:
        six = np.asarray(sol.summary_table, dtype=np.float64)
        p = six.shape[1]
        tables["summary"] = SummaryTable(
            "Summary", _column_names(sol, p), _SIX, six.T)
    elif sol.mean is not None:
        stats = {name: getattr(sol, name) for name in ("mean", "sd", "variance")
                 if getattr(sol, name) is not None}
        p = len(sol.mean)
        tables["statistics"] = SummaryTable(
            "Descriptive Statistics", _column_names(sol, p), tuple(stats),
            np.column_stack([np.asarray(v, dtype=np.float64)
                             for v in stats.values()]))
    fit = {
        "n_observations": int(sol._design.n),
        "n_variables": int(sol._design.p),
        "n_complete": None if sol.n_complete is None else int(sol.n_complete),
        "backend": sol.backend_name,
    }
    return Summary(_render(tables), tables, fit)


def _column_names(sol: DescriptiveSolution, p: int) -> tuple[str, ...]:
    return tuple(sol.columns or tuple(f"V{i+1}" for i in range(p)))


def _render(tables: dict[str, SummaryTable]) -> str:
    lines: list[str] = []
    if "summary" in tables:
        table = tables["summary"]
        cells = [[f"{v:.6f}" for v in row] for row in table.values]
        col_widths = [max(len(c), *(len(s) for s in cells_j))
                      for c, cells_j in zip(table.rows, cells)]
        label_width = max(len(lbl) for lbl in _SIX_LABELS)
        lines.append(" " * (label_width + 2) + "  ".join(
            c.rjust(w) for c, w in zip(table.rows, col_widths)))
        for i, label in enumerate(_SIX_LABELS):
            lines.append(label.ljust(label_width) + "  " + "  ".join(
                cells[j][i].rjust(w) for j, w in enumerate(col_widths)))
    elif "statistics" in tables:
        table = tables["statistics"]
        lines.append("Descriptive Statistics:")
        for col, row in zip(table.rows, table.values):
            parts = [f"  {col}:"]
            parts += [f"{_STAT_LABELS[name]}={v:.6f}"
                      for name, v in zip(table.columns, row)]
            lines.append(", ".join(parts))
    return "\n".join(lines)
