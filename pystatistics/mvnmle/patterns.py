"""
Pattern analysis utilities for MVN MLE.

Tools for analyzing missingness patterns in multivariate data.
"""

import numpy as np
from pystatistics.core.exceptions import ValidationError
from pystatistics.mvnmle._objectives._pattern_grouping import (
    group_rows_by_pattern,
)
from pystatistics.mvnmle.design import array_and_names, default_names
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class PatternInfo:
    """Information about a single missingness pattern.

    ``observed_indices`` / ``missing_indices`` are column positions;
    ``observed_variables`` / ``missing_variables`` are the same columns by
    name (``variable_names`` holds the names of all columns of the data).
    """
    pattern_id: int
    observed_indices: np.ndarray
    missing_indices: np.ndarray
    n_cases: int
    data: np.ndarray
    pattern_vector: np.ndarray
    variable_names: Tuple[str, ...] = ()

    @property
    def observed_variables(self) -> Tuple[str, ...]:
        """Names of the variables this pattern observes."""
        return tuple(self.variable_names[j] for j in self.observed_indices)

    @property
    def missing_variables(self) -> Tuple[str, ...]:
        """Names of the variables this pattern leaves missing."""
        return tuple(self.variable_names[j] for j in self.missing_indices)

    @property
    def n_observed(self) -> int:
        return len(self.observed_indices)

    @property
    def n_missing(self) -> int:
        return len(self.missing_indices)

    @property
    def percent_cases(self) -> float:
        return getattr(self, '_percent_cases', 0.0)

    @percent_cases.setter
    def percent_cases(self, value: float):
        self._percent_cases = value

    def __repr__(self) -> str:
        return (f"PatternInfo(id={self.pattern_id}, n_cases={self.n_cases}, "
                f"n_observed={self.n_observed}, n_missing={self.n_missing})")


@dataclass
class PatternSummary:
    """Summary statistics for all missingness patterns in a dataset."""
    n_patterns: int
    total_cases: int
    overall_missing_rate: float
    most_common_pattern: PatternInfo
    complete_cases: int
    complete_cases_percent: float
    variable_missing_rates: Dict[int, float]

    def __str__(self) -> str:
        lines = [
            f"Missingness Pattern Summary",
            f"=" * 40,
            f"Total patterns: {self.n_patterns}",
            f"Total cases: {self.total_cases}",
            f"Overall missing rate: {self.overall_missing_rate:.1%}",
            # complete_cases_percent and percent_cases are stored on a 0-100
            # scale (see analyze_patterns), so format them directly rather
            # than through ":.1%", which multiplies by 100 again.
            f"Complete cases: {self.complete_cases} ({self.complete_cases_percent:.1f}%)",
            f"Most common pattern: {self.most_common_pattern.n_cases} cases "
            f"({self.most_common_pattern.percent_cases:.1f}%)"
        ]
        return "\n".join(lines)


def identify_missingness_patterns(
    data: np.ndarray, names: Optional[Tuple[str, ...]] = None
) -> List[PatternInfo]:
    """
    Identify and extract all unique missingness patterns in the data.

    Rows are grouped by exact equality of their missingness masks (see
    ``_objectives/_pattern_grouping``), so the result is correct for any
    number of variables.

    Parameters
    ----------
    data : np.ndarray
        Data matrix with missing values as np.nan
    names : tuple of str, optional
        Variable names, one per column; ``x0, x1, ...`` when omitted.

    Returns
    -------
    List[PatternInfo]
        Patterns sorted by frequency (most common first), with
        ``pattern_id`` running from 1 in that order. Patterns with equal
        frequency are ordered lexicographically on the observed-indicator
        vector (``pattern_vector``, 0 = missing sorts before 1 = observed,
        variable 0 most significant).
    """
    n_obs = data.shape[0]
    if names is None:
        names = default_names(data.shape[1])
    if len(names) != data.shape[1]:
        raise ValidationError(
            f"names has {len(names)} entries but the data have "
            f"{data.shape[1]} columns"
        )
    groups = group_rows_by_pattern(data)

    patterns = []
    for group in groups:
        pattern_vector = (~np.isnan(data[group.row_indices[0]])).astype(int)
        patterns.append(PatternInfo(
            pattern_id=0,                       # assigned after sorting
            observed_indices=group.observed_indices,
            missing_indices=group.missing_indices,
            n_cases=group.n_obs,
            data=group.data,
            pattern_vector=pattern_vector,
            variable_names=tuple(names),
        ))

    patterns.sort(key=lambda p: (-p.n_cases, tuple(p.pattern_vector.tolist())))

    for i, pattern in enumerate(patterns):
        pattern.pattern_id = i + 1
        pattern.percent_cases = (pattern.n_cases / n_obs) * 100

    return patterns


def analyze_patterns(data, *, names=None) -> List[PatternInfo]:
    """
    Analyze missingness patterns in the data.

    Parameters
    ----------
    data : array-like
        Data matrix with missing values as np.nan.
        Can be NumPy array or pandas DataFrame; a DataFrame's column labels
        become the variable names.
    names : sequence of str, optional
        Variable names for array input (must match a DataFrame's columns).

    Returns
    -------
    List[PatternInfo]
        Patterns sorted by frequency (most common first).
    """
    data_array, names = array_and_names(data, names)

    if data_array.ndim != 2:
        raise ValidationError("Data must be 2-dimensional")

    if data_array.shape[0] < 1:
        raise ValidationError("Data must have at least one observation")

    if data_array.shape[1] < 1:
        raise ValidationError("Data must have at least one variable")

    return identify_missingness_patterns(data_array, names)


def pattern_summary(patterns: List[PatternInfo],
                   data_shape: Optional[Tuple[int, int]] = None) -> PatternSummary:
    """
    Generate summary statistics for missingness patterns.

    Parameters
    ----------
    patterns : List[PatternInfo]
        Pattern information from analyze_patterns()
    data_shape : Optional[Tuple[int, int]]
        Original data shape (n_obs, n_vars)

    Returns
    -------
    PatternSummary
    """
    if len(patterns) == 0:
        raise ValidationError("No patterns provided")

    n_patterns = len(patterns)
    total_cases = sum(p.n_cases for p in patterns)

    # Find complete cases
    complete_pattern = None
    for pattern in patterns:
        if len(pattern.missing_indices) == 0:
            complete_pattern = pattern
            break

    complete_cases = complete_pattern.n_cases if complete_pattern else 0
    complete_cases_percent = (complete_cases / total_cases * 100) if total_cases > 0 else 0

    most_common = max(patterns, key=lambda p: p.n_cases)

    # Overall missing rate
    if data_shape:
        n_obs, n_vars = data_shape
        total_possible_values = n_obs * n_vars
        total_observed_values = sum(p.n_cases * p.n_observed for p in patterns)
        overall_missing_rate = 1 - (total_observed_values / total_possible_values)

        variable_missing_rates = {}
        for var_idx in range(n_vars):
            var_observed_cases = sum(p.n_cases for p in patterns
                                   if var_idx in p.observed_indices)
            variable_missing_rates[var_idx] = 1 - (var_observed_cases / total_cases)
    else:
        overall_missing_rate = np.nan
        variable_missing_rates = {}

    return PatternSummary(
        n_patterns=n_patterns,
        total_cases=total_cases,
        overall_missing_rate=overall_missing_rate,
        most_common_pattern=most_common,
        complete_cases=complete_cases,
        complete_cases_percent=complete_cases_percent,
        variable_missing_rates=variable_missing_rates
    )
