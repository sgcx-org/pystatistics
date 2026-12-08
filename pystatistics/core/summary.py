"""
Structured summary objects.

``Solution.summary()`` returns a :class:`Summary`: the numbers behind the report
as labelled tables, the scalar fit statistics, and the printed report itself.
It plays the role of R's ``summary.lm`` object: printing it (or letting the
REPL / Jupyter display it) shows the report, while ``summary["means"]`` and
``summary.fit`` give the same numbers programmatically, without parsing text.

pandas is optional: :meth:`SummaryTable.to_dataframe` imports it on demand.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from pystatistics.core.exceptions import ValidationError


@dataclass(frozen=True)
class SummaryTable:
    """One labelled numeric table of a summary.

    ``values[i, j]`` is row ``rows[i]``, column ``columns[j]``.
    """

    title: str
    rows: tuple[str, ...]
    columns: tuple[str, ...]
    values: NDArray[np.float64] = field(repr=False)

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64)
        if values.shape != (len(self.rows), len(self.columns)):
            raise ValidationError(
                f"SummaryTable {self.title!r}: values shape {values.shape} does not "
                f"match {len(self.rows)} rows x {len(self.columns)} columns"
            )
        values = values.copy()
        values.setflags(write=False)
        object.__setattr__(self, "values", values)

    def column(self, name: str) -> NDArray[np.float64]:
        """The values of one column, in row order."""
        if name not in self.columns:
            raise KeyError(f"{name!r} is not a column of {self.title!r}; "
                           f"columns: {', '.join(self.columns)}")
        return self.values[:, self.columns.index(name)]

    def to_dict(self) -> dict[str, dict[str, float]]:
        """``{row: {column: value}}``."""
        return {r: {c: float(v) for c, v in zip(self.columns, row)}
                for r, row in zip(self.rows, self.values)}

    def to_dataframe(self) -> Any:
        """The table as a ``pandas.DataFrame`` (requires pandas)."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "SummaryTable.to_dataframe() requires pandas; install it with "
                "'pip install pandas', or use .values / .to_dict()."
            ) from exc
        return pd.DataFrame(self.values, index=list(self.rows),
                            columns=list(self.columns))


class Summary:
    """What ``summary()`` returns: tables, fit statistics, and the report.

    ``str(summary)`` / ``print(summary)`` give the report; ``summary[name]``
    gives a :class:`SummaryTable`; ``summary.fit`` maps statistic names to
    scalars.
    """

    __slots__ = ("_text", "_tables", "_fit")

    def __init__(self, text: str, tables: Mapping[str, SummaryTable],
                 fit: Mapping[str, Any]) -> None:
        self._text = text
        self._tables = MappingProxyType(dict(tables))
        self._fit = MappingProxyType(dict(fit))

    @property
    def text(self) -> str:
        """The printed report."""
        return self._text

    @property
    def tables(self) -> Mapping[str, SummaryTable]:
        """All tables, by name (read-only)."""
        return self._tables

    @property
    def fit(self) -> Mapping[str, Any]:
        """Scalar fit statistics, by name (read-only)."""
        return self._fit

    def __getitem__(self, name: str) -> SummaryTable:
        try:
            return self._tables[name]
        except KeyError:
            raise KeyError(f"No table {name!r} in this summary; tables: "
                           f"{', '.join(self._tables) or '(none)'}") from None

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return self._text

    def _repr_html_(self) -> str:
        return f"<pre>{html.escape(self._text)}</pre>"
