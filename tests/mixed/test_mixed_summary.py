"""summary() of mixed-model solutions returns a structured Summary."""

import numpy as np
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.mixed import glmm, grm_lmm, lmm


def test_lmm_summary(sleepstudy_like):
    d = sleepstudy_like
    r = lmm(d['y'], d['X'], groups={'subject': d['subject']},
            random_effects={'subject': ['1', 'days']},
            random_data={'days': d['days']})
    s = r.summary()
    assert isinstance(s, Summary)
    coef = s["coefficients"]
    assert coef.columns == ("estimate", "SE", "df", "t_value", "p_value")
    assert coef.rows == tuple(r.params.coefficient_names)
    assert_array_equal(coef.values, np.column_stack(
        [r.coefficients, r.standard_errors, r.df_satterthwaite,
         r.t_values, r.p_values]))
    re = s["random_effects"]
    assert re.rows == ("subject/(Intercept)", "subject/days", "Residual")
    assert_array_equal(re.column("variance"),
                       [vc.variance for vc in r.var_components]
                       + [r.params.residual_variance])
    assert np.isnan(re.values[0, 2]) and re.values[1, 2] == r.var_components[1].corr
    assert s["groups"].to_dict() == {"subject": {"n_groups": 18.0}}
    assert s.fit["method"] == "REML"
    assert s.fit["aic"] == r.aic and s.fit["converged"] is True
    assert str(s).startswith("Linear mixed model fit by REML")


def test_glmm_summary(glmm_binomial):
    d = glmm_binomial
    r = glmm(d['y'], d['X'], groups={'group': d['group']}, family='binomial')
    s = r.summary()
    assert isinstance(s, Summary)
    coef = s["coefficients"]
    assert coef.columns == ("estimate", "SE", "z_value", "p_value")
    assert_array_equal(coef.values, np.column_stack(
        [r.coefficients, r.standard_errors, r.z_values, r.p_values]))
    assert s["random_effects"].rows == ("group/(Intercept)",)
    assert s.fit["family"] == "binomial" and s.fit["deviance"] == r.deviance


def test_grm_summary():
    rng = np.random.default_rng(0)
    n, M = 300, 60
    W = rng.normal(size=(n, M))
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = X @ [1.0, 0.5] + W @ rng.normal(0, 0.1, M) + rng.normal(size=n)
    r = grm_lmm(y, X, W, names=("intercept", "age"))
    s = r.summary()
    assert isinstance(s, Summary)
    coef = s["coefficients"]
    assert coef.rows == ("intercept", "age")
    assert_array_equal(coef.values, np.column_stack(
        [r.coefficients, r.standard_errors, r.z_values, r.p_values]))
    assert_array_equal(s["variance_components"].column("variance"),
                       [r.var_genetic, r.var_residual])
    assert s.fit["heritability"] == r.heritability
    assert s.fit["rank"] == M
