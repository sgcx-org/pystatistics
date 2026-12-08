"""summary() returns a structured Summary whose tables match the solution."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.montecarlo import boot, boot_ci, permutation_test


def _stat(d, i):
    return np.array([d[i].mean(), d[i].std(ddof=1)])


def test_bootstrap_summary():
    x = np.random.default_rng(0).normal(5, 2, 30)
    sol = boot_ci(boot(x, _stat, 199, seed=1), ci_type=["percentile", "basic"])
    s = sol.summary()
    assert isinstance(s, Summary)
    t = s["statistics"]
    assert t.rows == ("t1*", "t2*")
    assert t.columns == ("original", "bias", "SE")
    assert_array_equal(t.column("original"), sol.t0)
    assert_array_equal(t.column("SE"), sol.standard_errors)
    assert_array_equal(s["ci_percentile"].values, sol.conf_int["percentile"])
    assert s["ci_basic"].columns == ("lower", "upper")
    assert s.fit["n_resamples"] == 199
    assert s.fit["conf_level"] == 0.95


def test_permutation_summary():
    rng = np.random.default_rng(1)
    sol = permutation_test(rng.normal(size=20), rng.normal(size=20),
                           lambda a, b: a.mean() - b.mean(), 199, seed=2)
    s = sol.summary()
    assert isinstance(s, Summary)
    assert dict(s.tables) == {}
    assert s.fit["p_value"] == sol.p_value
    assert s.fit["observed_stat"] == sol.observed_stat
