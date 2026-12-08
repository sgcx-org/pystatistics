"""LM / GLM / deviance-table summaries are Summary objects."""

import numpy as np
import pytest

from pystatistics.core.summary import Summary
from pystatistics.regression import deviance_table, drop1, fit


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(60), rng.normal(size=(60, 2))])
    y = X @ [1.0, 2.0, -1.0] + rng.normal(size=60)
    yb = (rng.random(60) < 0.5).astype(float)
    return X, y, yb


class TestLinearSummary:
    def test_coefficient_table_matches_solution(self, data):
        X, y, _ = data
        sol = fit(X, y, names=["(Intercept)", "a", "b"])
        s = sol.summary()
        assert isinstance(s, Summary)
        t = s["coefficients"]
        assert t.rows == ("(Intercept)", "a", "b")
        assert t.columns == ("estimate", "SE", "t_value", "p_value")
        np.testing.assert_array_equal(t.column("estimate"), sol.coefficients)
        np.testing.assert_array_equal(t.column("SE"), sol.standard_errors)
        np.testing.assert_array_equal(t.column("t_value"), sol.t_values)
        np.testing.assert_array_equal(t.column("p_value"), sol.p_values)

    def test_fit_statistics_and_residuals(self, data):
        X, y, _ = data
        sol = fit(X, y)
        s = sol.summary()
        assert s.fit["r_squared"] == sol.r_squared
        assert s.fit["df_residual"] == sol.df_residual
        assert (s.fit["f_df1"], s.fit["f_df2"]) == (2, 57)
        assert s.fit["f_statistic"] > 0 and 0 <= s.fit["f_p_value"] <= 1
        np.testing.assert_allclose(
            s["residuals"].values[0],
            np.quantile(sol.residuals, [0, .25, .5, .75, 1]))
        assert f"{s.fit['r_squared']:.6f}" in str(s)


class TestGLMSummary:
    def test_z_column_for_fixed_dispersion(self, data):
        X, _, yb = data
        sol = fit(X, yb, family="binomial")
        s = sol.summary()
        t = s["coefficients"]
        assert t.columns == ("estimate", "SE", "z_value", "p_value")
        np.testing.assert_array_equal(t.column("z_value"), sol.z_values)
        assert s.fit["family"] == "binomial" and s.fit["deviance"] == sol.deviance
        assert "Pr(>|z|)" in str(s)

    def test_t_column_for_estimated_dispersion(self, data):
        X, y, _ = data
        s = fit(X, np.abs(y) + 0.1, family="gamma").summary()
        assert s["coefficients"].columns[2] == "t_value"
        assert "Pr(>|t|)" in str(s)


class TestDevianceSummary:
    def test_sequential_table(self, data):
        X, _, yb = data
        tab = deviance_table(fit(X, yb, family="binomial"))
        s = tab.summary()
        t = s["deviance"]
        assert t.rows == tuple(r.term for r in tab.rows)
        assert t.columns == ("df", "deviance", "resid_df", "resid_deviance",
                             "statistic", "p_value")
        assert np.isnan(t.values[0, 0])  # the NULL row has no df
        np.testing.assert_array_equal(t.column("resid_deviance"),
                                      [r.resid_deviance for r in tab.rows])
        assert s.fit == {"kind": "sequential", "test": tab.test}

    def test_drop1_has_aic(self, data):
        X, _, yb = data
        tab = drop1(fit(X, yb, family="binomial"))
        t = tab.summary()["deviance"]
        np.testing.assert_array_equal(t.column("AIC"), [r.aic for r in tab.rows])
