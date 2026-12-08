"""``summary()`` of the survival solutions returns a structured ``Summary``."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.survival import (
    cox_zph, coxph, discrete_time, kaplan_meier, survdiff,
)

rng = np.random.default_rng(7)
N = 40
TIME = np.round(rng.exponential(5, N), 1) + 0.1
EVENT = (rng.random(N) < 0.7).astype(float)
X = rng.normal(size=(N, 2))
GROUP = rng.integers(0, 2, N)


def test_km_summary():
    km = kaplan_meier(TIME, EVENT)
    s = km.summary()
    assert isinstance(s, Summary)
    t = s["survival"]
    assert t.columns == ("time", "n_risk", "n_events", "survival", "SE",
                         "lower", "upper")
    assert len(t.rows) == len(km.time)          # all rows, not just the 20 printed
    assert_array_equal(t.column("time"), km.time)
    assert_array_equal(t.column("survival"), km.survival)
    assert_array_equal(t.column("upper"), km.ci_upper)
    assert s.fit["n_observations"] == N
    assert s.fit["median_survival"] == km.median_survival


def test_stratified_km_summary():
    sol = kaplan_meier(TIME, EVENT, strata=np.array(["a", "b"])[GROUP])
    s = sol.summary()
    assert s["strata"].rows == ("a", "b")
    assert_array_equal(s["strata"].column("n_observations"),
                       [sol["a"].n_observations, sol["b"].n_observations])
    assert_array_equal(s["survival_b"].column("survival"), sol["b"].survival)
    assert str(sol["a"].summary()) in str(s)


def test_cox_summary():
    fit = coxph(TIME, EVENT, X, names=["age", "sex"])
    s = fit.summary()
    assert isinstance(s, Summary)
    c = s["coefficients"]
    assert c.rows == ("age", "sex")
    assert c.columns == ("estimate", "SE", "z_value", "p_value", "hazard_ratio")
    assert_array_equal(c.column("estimate"), fit.coefficients)
    assert_array_equal(c.column("p_value"), fit.p_values)
    assert_array_equal(s["hazard_ratios"].column("lower"), np.exp(fit.conf_int[:, 0]))
    assert s.fit["n_events"] == fit.n_events
    assert s.fit["concordance"] == fit.concordance


def test_robust_cox_summary_has_naive_se():
    fit = coxph(TIME, EVENT, X, robust=True)
    c = fit.summary()["coefficients"]
    assert_array_equal(c.column("SE"), fit.standard_errors)
    assert_array_equal(c.column("naive_SE"), fit.naive_standard_errors)


def test_discrete_summary():
    fit = discrete_time(np.ceil(TIME), EVENT, X)
    s = fit.summary()
    assert_array_equal(s["coefficients"].column("SE"), fit.standard_errors)
    assert s.fit["deviance"] == fit.glm_deviance
    assert s.fit["converged"] is fit.converged


def test_logrank_summary():
    sol = survdiff(TIME, EVENT, GROUP)
    s = sol.summary()
    g = s["groups"]
    assert g.rows == ("0", "1")
    assert_array_equal(g.column("observed"), sol.observed)
    assert_array_equal(g.column("expected"), sol.expected)
    assert s.fit["statistic"] == sol.statistic
    assert s.fit["df"] == sol.df


def test_zph_summary():
    z = cox_zph(coxph(TIME, EVENT, X, names=["age", "sex"]))
    s = z.summary()
    t = s["tests"]
    assert t.rows == ("age", "sex", "GLOBAL")
    assert_array_equal(t.column("chisq"), z.chisq)
    assert_array_equal(t.column("p_value"), z.p_values)
    assert s.fit["transform"] == "km"
