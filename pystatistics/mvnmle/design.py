"""
MVNDesign: data wrapper for MVN MLE with missing values.

Wraps a data matrix and provides validation and metadata for
the MVN MLE pipeline. Follows pystatistics Design pattern.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from numpy.typing import NDArray

from pystatistics.core.exceptions import ValidationError


def array_and_names(data, names=None) -> tuple[NDArray, tuple[str, ...] | None]:
    """Convert array-like ``data`` to float64 and resolve its variable names.

    A DataFrame's column labels are the names; ``names`` supplies them for a
    bare array and must agree with a DataFrame's labels when both are given.
    Returns ``(array, names)``, with ``names`` None when neither source names
    the columns. The length of ``names`` is checked by the caller against the
    array's column count.
    """
    frame_names = None
    if hasattr(data, 'columns') and hasattr(data, 'values'):
        frame_names = tuple(str(c) for c in data.columns)
    if hasattr(data, 'values'):
        data_array = np.asarray(data.values, dtype=np.float64)
    else:
        data_array = np.asarray(data, dtype=np.float64)

    if names is None:
        return data_array, frame_names
    names = tuple(str(nm) for nm in names)
    if frame_names is not None and names != frame_names:
        raise ValidationError(
            f"names={list(names)!r} disagree with the DataFrame's columns "
            f"{list(frame_names)!r}. Rename the DataFrame columns, or omit "
            f"names to use them."
        )
    return data_array, names


def default_names(p: int) -> tuple[str, ...]:
    """Positional variable names ``x0, x1, ...`` for unnamed columns."""
    return tuple(f"x{j}" for j in range(p))


@dataclass(frozen=True)
class MVNDesign:
    """
    Design for multivariate normal MLE with missing data.

    Wraps a data matrix (n observations x p variables) that may contain
    NaN values representing missing data. Immutable after construction.

    Construction:
        MVNDesign.from_array(data)
        MVNDesign.from_array(data, names=['age', 'weight'])
        MVNDesign.from_datasource(ds, columns=['a', 'b', 'c'])

    Variable names travel with the design: a pandas DataFrame's column labels
    are kept, ``names=`` supplies them for a bare array, and a DataSource's
    selected column keys are used. Without any of these, the variables are
    named ``x0, x1, ...`` after their column positions.
    """
    _data: NDArray[np.floating[Any]]
    _n: int
    _p: int
    _names: tuple[str, ...]

    @classmethod
    def from_array(cls, data, *, names=None) -> MVNDesign:
        """
        Build MVNDesign from array-like data.

        Parameters
        ----------
        data : array-like
            2D data matrix. Can be numpy array, pandas DataFrame,
            or any array-like with .values attribute.
        names : sequence of str, optional
            Variable names, one per column. For a DataFrame the column labels
            are used; passing ``names`` that differ from them raises.
        """
        data_array, names = array_and_names(data, names)
        return cls._build(data_array, names)

    @classmethod
    def from_datasource(cls, source, *, columns: list[str] | None = None) -> MVNDesign:
        """
        Build MVNDesign from a DataSource.

        Parameters
        ----------
        source : DataSource
            Data source providing columns
        columns : list of str, optional
            Column names to include. If None, uses all columns.
        """
        if columns is not None:
            arrays = []
            for col in columns:
                arr = source[col]
                if hasattr(arr, 'cpu'):
                    arr = arr.cpu().numpy()
                arr = np.asarray(arr, dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                arrays.append(arr)
            data_array = np.hstack(arrays)
            if data_array.shape[1] != len(columns):
                raise ValidationError(
                    f"columns={list(columns)!r} select {data_array.shape[1]} "
                    f"variables; each named column must be one-dimensional so "
                    f"that every variable has a name."
                )
            return cls._build(data_array, tuple(str(c) for c in columns))
        elif 'data' in source:
            data_array = np.asarray(source['data'], dtype=np.float64)
        else:
            keys = list(source.keys())
            if not keys:
                raise ValidationError("DataSource has no columns")
            arrays = []
            for key in keys:
                arr = source[key]
                if hasattr(arr, 'cpu'):
                    arr = arr.cpu().numpy()
                arr = np.asarray(arr, dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                arrays.append(arr)
            data_array = np.hstack(arrays)

        return cls._build(data_array, None)

    @classmethod
    def _build(cls, data: NDArray, names: tuple[str, ...] | None) -> MVNDesign:
        """Internal builder with validation."""
        if data.ndim != 2:
            raise ValidationError(
                f"Data must be 2D (observations x variables), got {data.ndim}D"
            )

        n, p = data.shape

        if n < 2:
            raise ValidationError(f"Need at least 2 observations, got {n}")

        if p < 1:
            raise ValidationError(f"Need at least 1 variable, got {p}")

        # Check for inf values (NaN is expected)
        non_finite_mask = ~np.isfinite(data) & ~np.isnan(data)
        if np.any(non_finite_mask):
            loc = np.where(non_finite_mask)
            raise ValidationError(
                f"Data contains infinite values (first at row {loc[0][0]}, col {loc[1][0]})"
            )

        # Check for all-NaN rows
        all_nan_rows = np.all(np.isnan(data), axis=1)
        if np.any(all_nan_rows):
            raise ValidationError(
                f"Data contains {int(np.sum(all_nan_rows))} rows with all missing values"
            )

        # Check for all-NaN columns
        all_nan_cols = np.all(np.isnan(data), axis=0)
        if np.any(all_nan_cols):
            col_idx = np.where(all_nan_cols)[0][0]
            raise ValidationError(
                f"Variable at column {col_idx} is completely missing"
            )

        if names is None:
            names = default_names(p)
        if len(names) != p:
            raise ValidationError(
                f"names has {len(names)} entries but the data have {p} columns"
            )
        if len(set(names)) != p:
            dupes = sorted({nm for nm in names if names.count(nm) > 1})
            raise ValidationError(f"Variable names must be unique; repeated: {dupes}")

        return cls(_data=data, _n=n, _p=p, _names=names)

    def with_data(self, data: NDArray) -> MVNDesign:
        """A design over ``data`` (same shape) that keeps these variable names."""
        if data.shape != self._data.shape:
            raise ValidationError(
                f"with_data expects shape {self._data.shape}, got {data.shape}"
            )
        return MVNDesign._build(np.asarray(data, dtype=np.float64), self._names)

    @property
    def data(self) -> NDArray[np.floating[Any]]:
        """Data matrix (n x p), may contain NaN."""
        return self._data

    @property
    def names(self) -> tuple[str, ...]:
        """Variable names, one per column."""
        return self._names

    @property
    def n(self) -> int:
        """Number of observations."""
        return self._n

    @property
    def p(self) -> int:
        """Number of variables."""
        return self._p

    @property
    def n_missing(self) -> int:
        """Total number of missing values."""
        return int(np.sum(np.isnan(self._data)))

    @property
    def missing_rate(self) -> float:
        """Overall missing rate (0.0 to 1.0)."""
        return self.n_missing / (self._n * self._p)

    @property
    def has_missing(self) -> bool:
        """Whether data has any missing values."""
        return self.n_missing > 0

    def __repr__(self) -> str:
        return (
            f"MVNDesign(n={self._n}, p={self._p}, "
            f"missing_rate={self.missing_rate:.1%})"
        )
