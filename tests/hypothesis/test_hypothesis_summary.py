"""summary() returns a structured Summary whose tables match the solution."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.hypothesis import fisher_test, t_test


def test_t_test_summary():
    sol = t_test([1.0, 2.5, 3.0, 4.5, 5.0], [2.0, 4.0, 5.5, 6.0, 7.5])
    s = sol.summary()
    assert isinstance(s, Summary)
    est = s["estimate"]
    assert est.rows == tuple(sol.estimate)
    assert est.columns == ("estimate",)
    assert_array_equal(est.values[:, 0], list(sol.estimate.values()))
    par = s["parameter"]
    assert par.rows == ("df",)
    assert_array_equal(par.values[:, 0], [sol.parameter["df"]])
    assert s.fit["statistic"] == sol.statistic
    assert s.fit["p_value"] == sol.p_value
    assert (s.fit["conf_lower"], s.fit["conf_upper"]) == tuple(sol.conf_int)
    assert s.fit["method"] == sol.method


def test_absent_pieces_have_no_table():
    sol = fisher_test(np.array([[3, 1], [1, 3]]), conf_int=False)
    s = sol.summary()
    assert "parameter" not in s.tables
    assert s.fit["conf_lower"] is None
    assert s.fit["null_name"] == "odds ratio"
