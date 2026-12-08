"""GAMSolution.summary() returns a structured Summary."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.gam import gam, s


def _data():
    rng = np.random.default_rng(42)
    x = np.sort(rng.uniform(0.0, 1.0, 200))
    z = rng.normal(size=200)
    y = np.sin(2.0 * np.pi * x) + 0.5 * z + rng.normal(0.0, 0.2, 200)
    return x, z, y


def test_gam_summary_tables():
    x, z, y = _data()
    X = np.column_stack([np.ones_like(z), z])
    sol = gam(y, X, names=["(Intercept)", "z"], smooths=[s("x")],
              smooth_data={"x": x})
    summ = sol.summary()
    assert isinstance(summ, Summary)
    coef = summ["coefficients"]
    assert coef.rows == ("(Intercept)", "z")
    assert coef.columns == ("estimate", "SE", "t_value", "p_value")
    assert_array_equal(coef.column("estimate"), list(sol.coef.values()))
    assert_array_equal(coef.column("SE"), sol.standard_errors[:2])
    sm = summ["smooth_terms"]
    si = sol.smooth_terms[0]
    assert sm.rows == ("s(x)",)
    assert sm.columns == ("edf", "ref_df", "statistic", "p_value")
    assert_array_equal(sm.values, [[si.edf, si.ref_df, si.chi_sq, si.p_value]])
    assert summ.fit["formula"] == "y ~ z + s(x)"
    assert summ.fit["r_squared_adj"] == sol.r_squared_adj
    assert summ.fit["smooth_statistic"] == "F"
    assert "Formula: y ~ z + s(x)" in str(summ)


def test_gam_summary_known_scale_uses_z():
    x, _, _ = _data()
    yp = np.random.default_rng(4).poisson(np.exp(1.0 + np.sin(3 * x))).astype(float)
    summ = gam(yp, smooths=[s("x")], smooth_data={"x": x},
               family="poisson").summary()
    assert summ["coefficients"].columns[2] == "z_value"
    assert summ.fit["dispersion_fixed"] is True
    assert summ.fit["smooth_statistic"] == "Chi.sq"
