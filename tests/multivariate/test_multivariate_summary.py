"""PCA / factor-analysis summary() returns a structured Summary."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.multivariate import factor_analysis, pca


def _data():
    rng = np.random.default_rng(11)
    F = rng.normal(size=(200, 2))
    L = np.array([[.9, 0], [.8, .1], [.7, 0], [0, .9], [.05, .8], [0, .7]])
    return F @ L.T + rng.normal(0, .5, (200, 6))


def test_pca_summary():
    sol = pca(_data())
    summ = sol.summary()
    assert isinstance(summ, Summary)
    imp = summ["importance"]
    assert imp.rows == tuple(f"PC{i}" for i in range(1, 7))
    assert imp.columns == ("sdev", "explained_variance_ratio",
                           "cumulative_variance_ratio")
    assert_array_equal(imp.values, np.column_stack(
        [sol.sdev, sol.explained_variance_ratio, sol.cumulative_variance_ratio]))
    assert summ.fit["n_observations"] == 200 and summ.fit["scaled"] is False


def test_factor_summary():
    names = [f"v{i}" for i in range(6)]
    sol = factor_analysis(_data(), n_factors=2, names=names)
    summ = sol.summary()
    assert isinstance(summ, Summary)
    assert summ["loadings"].rows == tuple(names)
    assert summ["loadings"].columns == ("Factor1", "Factor2")
    assert_array_equal(summ["loadings"].values, sol.loadings)
    assert_array_equal(summ["uniquenesses"].column("uniquenesses"),
                       sol.uniquenesses)
    ss = np.sum(sol.loadings ** 2, axis=0)
    assert_array_equal(summ["variance"].column("ss_loadings"), ss)
    assert summ.fit["statistic"] == sol.chi_sq
    assert summ.fit["dof"] == sol.dof and summ.fit["p_value"] == sol.p_value
    assert "The chi square statistic is" in str(summ)
