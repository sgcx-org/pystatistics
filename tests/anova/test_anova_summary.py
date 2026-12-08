"""summary() returns a structured Summary whose tables match the solution."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.anova import anova_oneway, anova_posthoc, anova_rm, levene_test
from pystatistics.core.summary import Summary


def test_anova_summary(oneway_balanced):
    y, group = oneway_balanced
    sol = anova_oneway(y, group)
    s = sol.summary()
    assert isinstance(s, Summary)
    t = s["anova"]
    assert t.rows == tuple(r.term for r in sol.table)
    assert t.columns == ("df", "sum_sq", "mean_sq", "f_value", "p_value")
    assert_array_equal(t.column("sum_sq"), [r.sum_sq for r in sol.table])
    assert_array_equal(t.column("f_value")[:-1],
                       [r.f_value for r in sol.table[:-1]])
    assert np.isnan(t.column("f_value")[-1])  # Residuals row
    e = s["effect_sizes"]
    assert_array_equal(e.column("eta_squared"), list(sol.eta_squared.values()))
    assert s.fit["n_observations"] == sol.n_obs
    assert s.fit["ss_type"] == 1


def test_anova_rm_summary(rm_within_3):
    y, subj, cond = rm_within_3
    sol = anova_rm(y, subj, within={'condition': cond})
    s = sol.summary()
    assert isinstance(s, Summary)
    assert s["anova"].rows == tuple(r.term for r in sol.table)
    assert_array_equal(s["anova"].column("df"), [r.df for r in sol.table])
    sph = s["sphericity"]
    assert sph.rows == tuple(x.factor for x in sol.sphericity)
    assert_array_equal(sph.column("mauchly_w"),
                       [x.mauchly_w for x in sol.sphericity])
    assert s.fit["n_subjects"] == sol.n_subjects
    assert s.fit["correction"] == sol.correction


def test_posthoc_and_levene_summary(oneway_balanced):
    y, group = oneway_balanced
    ph = anova_posthoc(anova_oneway(y, group))
    s = ph.summary()
    assert isinstance(s, Summary)
    t = s["comparisons"]
    assert t.rows == tuple(f"{c.group2}-{c.group1}" for c in ph.comparisons)
    assert t.columns == ("diff", "lower", "upper", "p_value")
    assert_array_equal(t.column("p_value"), [c.p_value for c in ph.comparisons])
    assert s.fit["method"] == "tukey"

    lev = levene_test(y, group)
    s = lev.summary()
    assert isinstance(s, Summary)
    assert s.fit["f_value"] == lev.f_value
    assert s.fit["df_within"] == lev.df_within
    assert s.fit["method"] == "Brown-Forsythe"
