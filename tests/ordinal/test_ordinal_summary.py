"""OrdinalSolution.summary() returns a structured Summary."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.ordinal import polr


def _data():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 2))
    y = np.digitize(X @ [1.0, -0.5] + rng.logistic(size=300), [-1, 0.5])
    return y, X


def test_polr_summary_tables():
    y, X = _data()
    sol = polr(y, X, names=['age', 'income'],
               category_names=['low', 'medium', 'high'])
    summ = sol.summary()
    assert isinstance(summ, Summary)
    coef = summ["coefficients"]
    assert coef.rows == ('age', 'income')
    assert coef.columns == ("estimate", "SE", "z_value", "p_value")
    assert_array_equal(coef.values, np.column_stack(
        [sol.coefficients, sol.standard_errors, sol.z_values, sol.p_values]))
    thr = summ["thresholds"]
    assert thr.rows == ('low|medium', 'medium|high')
    assert_array_equal(thr.values, np.column_stack(
        [sol.threshold_values, sol.threshold_standard_errors,
         sol.threshold_z_values]))
    assert summ.fit["aic"] == sol.aic and summ.fit["link"] == "logit"


def test_polr_summary_thresholds_only():
    y, X = _data()
    summ = polr(y, np.empty((300, 0))).summary()
    assert summ["coefficients"].values.shape == (0, 4)
    assert len(summ["thresholds"].rows) == 2
