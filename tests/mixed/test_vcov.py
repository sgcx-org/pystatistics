"""Fixed-effect covariance (``vcov``) of LMMSolution / GLMMSolution.

R agreement: ``references/vcov_reference.json``, written by
``references/generate_vcov_fixtures.R`` (lme4: ``vcov(lmer)`` for random
intercept REML/ML, correlated random slope and crossed models;
``vcov(glmer, use.hessian = FALSE)`` for binomial and Poisson GLMMs).
Contract checks: labels, symmetry, ``standard_errors == sqrt(diag(vcov))``
exactly, and loud failure on collinear fixed effects.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pystatistics.core.exceptions import SingularMatrixError
from pystatistics.mixed import glmm, lmm

REFERENCE = Path(__file__).parent / "references" / "vcov_reference.json"
LMM_CASES = ("lmm_intercept_reml", "lmm_intercept_ml", "lmm_slope",
             "lmm_crossed")
GLMM_CASES = ("glmm_binomial", "glmm_poisson")


@pytest.fixture(scope="module")
def reference():
    with open(REFERENCE) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def fits(reference):
    out = {}
    for case in LMM_CASES:
        ref = reference[case]
        X = np.asarray(ref["X"], dtype=float)
        groups = {k: np.asarray(v) for k, v in ref["groups"].items()}
        kwargs = {}
        if ref["slope"]:
            kwargs = {"random_effects": {"g": ["1", "x1"]},
                      "random_data": {"x1": X[:, 1]}}
        out[case] = lmm(np.asarray(ref["y"], dtype=float), X, groups,
                        reml=ref["reml"], compute_satterthwaite=False,
                        **kwargs)
    for case in GLMM_CASES:
        ref = reference[case]
        groups = {k: np.asarray(v) for k, v in ref["groups"].items()}
        out[case] = glmm(np.asarray(ref["y"], dtype=float),
                         np.asarray(ref["X"], dtype=float), groups,
                         family=ref["family"])
    return out


# Both sides stop an optimizer over the variance parameters, so agreement is
# to optimizer tolerance, not rounding. Observed: LMM vcov within 3.4e-6 of
# lme4, GLMM within 5e-5 (coefficients within 4.3e-4, inside the module's
# GLMM tolerance of 1e-3 in test_r_validation.py).
@pytest.mark.parametrize("case", LMM_CASES)
def test_lmm_vcov_matches_lme4(reference, fits, case):
    ref, sol = reference[case], fits[case]
    np.testing.assert_allclose(sol.coefficients, ref["coefficients"],
                               rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(sol.vcov, np.asarray(ref["vcov"]),
                               rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("case", GLMM_CASES)
def test_glmm_vcov_matches_lme4(reference, fits, case):
    ref, sol = reference[case], fits[case]
    np.testing.assert_allclose(sol.coefficients, ref["coefficients"],
                               rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(sol.vcov, np.asarray(ref["vcov"]),
                               rtol=2e-4, atol=1e-8)


@pytest.mark.parametrize("case", GLMM_CASES)
def test_glmm_vcov_is_not_lme4_hessian_default(reference, case):
    """Documents the choice: lme4's default vcov(glmer) (use.hessian = TRUE)
    is a different estimator, and differs materially on these fits."""
    ref = reference[case]
    rel = np.abs(np.asarray(ref["vcov_hessian"]) / np.asarray(ref["vcov"]) - 1)
    assert rel.max() > 1e-2


@pytest.mark.parametrize("case", LMM_CASES + GLMM_CASES)
def test_vcov_contract(reference, fits, case):
    sol = fits[case]
    vcov = sol.vcov
    # lmm/glmm take no names=: fixed effects are labelled (Intercept), X1, ...
    assert sol.parameter_names == ("(Intercept)", "X1", "X2")
    assert tuple(sol.coef) == sol.parameter_names
    assert vcov.shape == (3, 3)
    np.testing.assert_array_equal(vcov, vcov.T)
    np.testing.assert_array_equal(sol.standard_errors, np.sqrt(np.diag(vcov)))


def test_singular_schur_factor_gives_no_vcov():
    from pystatistics.mixed.solvers import _fixed_effect_vcov
    RX = np.array([[1.0, 0.0], [2.0, 0.0]])      # singular lower factor
    assert _fixed_effect_vcov(RX, 1.0) is None


def test_vcov_raises_when_singular(fits):
    import dataclasses
    from pystatistics.core.result import Result
    from pystatistics.mixed.solution import GLMMSolution, LMMSolution
    for case, cls in (("lmm_intercept_reml", LMMSolution),
                      ("glmm_binomial", GLMMSolution)):
        res = fits[case]._result
        params = dataclasses.replace(res.params, vcov=None)
        sol = cls(Result(params=params, info=res.info, timing=res.timing,
                         backend_name=res.backend_name, warnings=res.warnings))
        with pytest.raises(SingularMatrixError, match="collinear"):
            sol.vcov
