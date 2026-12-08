"""summary() returns a structured Summary whose tables match the solution."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.descriptive import cov, summary


def test_six_number_summary():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2))
    sol = summary(X)
    s = sol.summary()
    assert isinstance(s, Summary)
    t = s["summary"]
    assert t.rows == ("V1", "V2")
    assert t.columns == ("min", "1Q", "median", "mean", "3Q", "max")
    assert_array_equal(t.values, sol.summary_table.T)
    assert s.fit["n_observations"] == 30
    assert s.fit["n_variables"] == 2


def test_no_printable_statistics():
    s = cov(np.random.default_rng(1).normal(size=(10, 2))).summary()
    assert isinstance(s, Summary)
    assert dict(s.tables) == {}
    assert str(s) == ""
