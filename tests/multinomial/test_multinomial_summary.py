"""MultinomialSolution.summary() returns a structured Summary."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.multinomial import multinom


def test_multinom_summary_tables():
    rng = np.random.default_rng(5)
    n = 300
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    y = rng.integers(0, 3, n)
    sol = multinom(y, X, names=["intercept", "x1", "x2"],
                   category_names=["A", "B", "C"])
    summ = sol.summary()
    assert isinstance(summ, Summary)
    coef = summ["coefficients"]
    assert coef.columns == ("estimate", "SE", "z_value", "p_value")
    assert coef.rows == ("A:intercept", "A:x1", "A:x2",
                         "B:intercept", "B:x1", "B:x2")
    assert_array_equal(coef.column("estimate"), sol.coefficient_matrix.ravel())
    assert_array_equal(coef.column("SE"), sol.standard_errors.ravel())
    assert_array_equal(coef.column("z_value"), sol.z_values.ravel())
    assert_array_equal(coef.column("p_value"), sol.p_values.ravel())
    assert summ.fit["reference"] == "C"
    assert summ.fit["aic"] == sol.aic and summ.fit["deviance"] == sol.deviance
    assert 'class "A" (vs reference "C")' in str(summ)
