"""``MCARTestSolution.summary()`` returns a structured ``Summary``."""

import numpy as np

from pystatistics.core.summary import Summary
from pystatistics.mvnmle import little_mcar_test


def test_mcar_summary():
    rng = np.random.default_rng(3)
    data = rng.normal(size=(80, 3))
    data[rng.random((80, 3)) < 0.2] = np.nan
    res = little_mcar_test(data)
    s = res.summary()
    assert isinstance(s, Summary)
    assert s.tables == {}
    assert s.fit["statistic"] == res.statistic
    assert s.fit["df"] == res.df
    assert s.fit["p_value"] == res.p_value
    assert s.fit["rejected"] is bool(res.rejected)
    assert s.fit["n_patterns"] == res.n_patterns
    assert all(type(v) in (int, float, bool, str) for v in s.fit.values())
    assert str(s).startswith("MCAR Test Results")
