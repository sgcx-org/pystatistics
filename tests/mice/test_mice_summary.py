"""``summary()`` of MICE and pooled solutions returns a structured ``Summary``."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.mice import mice, pool


def _data():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(30, 3))
    data[rng.random((30, 3)) < 0.2] = np.nan
    data[:, 0] = rng.normal(size=30)                # one complete column
    return data


def test_mice_summary():
    data = _data()
    sol = mice(data, seed=1, n_imputations=2, max_iter=2)
    s = sol.summary()
    assert isinstance(s, Summary)
    t = s["imputed"]
    assert t.rows == tuple(sol._design.col_names[j] for j in sol.incomplete_columns)
    assert t.columns == ("n_missing",)
    assert_array_equal(t.column("n_missing"),
                       np.isnan(data[:, list(sol.incomplete_columns)]).sum(axis=0))
    assert s.fit["n_imputations"] == 2
    assert s.fit["n_observations"] == 30
    assert "method='pmm'" in str(s)


def test_pooled_summary():
    rng = np.random.default_rng(1)
    res = pool(rng.normal(size=(5, 3)), rng.random((5, 3)), df_complete=20,
               conf_level=0.9)
    s = res.summary()
    assert isinstance(s, Summary)
    t = s["estimates"]
    assert t.rows == ("0", "1", "2")
    assert t.columns == ("estimate", "SE", "df", "lower", "upper", "fmi")
    assert_array_equal(t.column("estimate"), res.estimate)
    assert_array_equal(t.column("SE"), res.standard_errors)
    assert_array_equal(t.values[:, 3:5], res.conf_int)
    assert s.fit["conf_level"] == 0.9
    assert "90% CI" in str(s)


def test_scalar_pooled_summary_has_one_row():
    s = pool([1.0, 2.0, 3.0], [0.4, 0.5, 0.6]).summary()
    assert s["estimates"].values.shape == (1, 6)
    assert s.fit["n_imputations"] == 3
