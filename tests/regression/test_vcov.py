"""Coefficient covariance (``vcov``) of LinearSolution / GLMSolution.

R agreement: ``references/vcov_reference.json``, written by
``references/generate_vcov_fixtures.R`` (``stats::vcov`` on lm and glm fits,
including weighted fits and the binomial, Poisson, Gamma and inverse Gaussian
families). Contract checks: labels, symmetry, ``standard_errors ==
sqrt(diag(vcov))`` exactly, and loud failure where no covariance exists.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pystatistics.core.exceptions import SingularMatrixError, ValidationError
from pystatistics.regression import fit
from pystatistics.regression.families import resolve_family

REFERENCE = Path(__file__).parent / "references" / "vcov_reference.json"
LM_CASES = ("lm", "lm_weighted")
GLM_CASES = (
    "glm_gaussian", "glm_binomial", "glm_binomial_probit", "glm_poisson",
    "glm_poisson_weighted", "glm_gamma", "glm_inverse_gaussian",
)


@pytest.fixture(scope="module")
def reference():
    with open(REFERENCE) as f:
        return json.load(f)


def _refit(ref):
    kwargs = {"names": ref["names"]}
    if ref["weights"] is not None:
        kwargs["weights"] = np.asarray(ref["weights"], dtype=float)
    if ref["family"] is not None:
        family = resolve_family(ref["family"]).__class__(link=ref["link"])
        kwargs["family"] = family
    return fit(np.asarray(ref["X"], dtype=float),
               np.asarray(ref["y"], dtype=float), **kwargs)


@pytest.mark.parametrize("case", LM_CASES + GLM_CASES)
def test_vcov_matches_r(reference, case):
    ref = reference[case]
    sol = _refit(ref)
    np.testing.assert_allclose(sol.coefficients, ref["coefficients"],
                               rtol=1e-8, atol=1e-10)
    # LM is closed form (QR): agreement to rounding. GLMs stop IRLS at a
    # tolerance on both sides. Inverse Gaussian: R's summary.glm forms the
    # Pearson X^2 from the working weights of the PREVIOUS IRLS iteration, so
    # its dispersion trails sum(residuals(fit, "pearson")^2) / df -- which
    # PyStatistics matches to rounding -- by 1.6e-5 here (R's default
    # epsilon = 1e-8 leaves this fit 10 iterations in, not fully converged).
    rtol = {"glm_inverse_gaussian": 5e-5}.get(
        case, 1e-9 if case in LM_CASES else 1e-6)
    np.testing.assert_allclose(sol.vcov, np.asarray(ref["vcov"]),
                               rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("case", LM_CASES + GLM_CASES)
def test_vcov_contract(reference, case):
    ref = reference[case]
    sol = _refit(ref)
    vcov = sol.vcov
    p = len(ref["names"])
    assert vcov.shape == (p, p)
    assert sol.parameter_names == tuple(ref["names"])
    assert tuple(sol.coef) == sol.parameter_names
    np.testing.assert_array_equal(vcov, vcov.T)
    np.testing.assert_array_equal(sol.standard_errors, np.sqrt(np.diag(vcov)))


def test_default_labels():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(40), rng.normal(size=(40, 2))])
    y = X @ [1.0, 2.0, 3.0] + rng.normal(size=40)
    sol = fit(X, y)
    assert sol.parameter_names == ("B[0]", "B[1]", "B[2]")
    assert sol.vcov.shape == (3, 3)


def _collinear():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(50), rng.normal(size=(50, 2))])
    X = np.column_stack([X, 2.0 * X[:, 1]])
    y = X[:, :3] @ [1.0, 2.0, 3.0] + rng.normal(size=50)
    return X, y


def test_lm_rank_deficient_raises():
    X, y = _collinear()
    sol = fit(X, y, names=["(Intercept)", "a", "b", "a2"])
    with pytest.raises(SingularMatrixError, match="rank-deficient"):
        sol.vcov


def test_ridge_vcov_raises():
    from pystatistics.regression import ridge
    rng = np.random.default_rng(2)
    X = np.column_stack([np.ones(40), rng.normal(size=(40, 2))])
    y = X @ [1.0, 2.0, 3.0] + rng.normal(size=40)
    sol = ridge(X, y, l2=1.0)
    with pytest.raises(ValidationError, match="penalized"):
        sol.vcov
    assert np.all(np.isnan(sol.standard_errors))


def test_lm_no_residual_df_raises():
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(3), rng.normal(size=(3, 2))])
    sol = fit(X, rng.normal(size=3))
    with pytest.raises(ValidationError, match="residual degrees of freedom"):
        sol.vcov


def test_gram_path_accepts_ill_conditioned_full_rank():
    """GPU fits carry no QR factor; their covariance comes from a float64
    Gram whose rank is judged in float64, so an ill-conditioned but
    full-rank design (cond(X) ~ 2e4) still gets a covariance."""
    from pystatistics.regression._vcov import vcov_from_gram
    rng = np.random.default_rng(4)
    x = rng.standard_normal(4000)
    X = np.column_stack([np.ones(4000), x, x + 1e-4 * rng.standard_normal(4000)])
    V = vcov_from_gram(X.T @ X, 1.0)
    np.testing.assert_allclose(V, np.linalg.inv(X.T @ X), rtol=1e-6)


def test_gram_path_rejects_singular():
    from pystatistics.regression._vcov import vcov_from_gram
    rng = np.random.default_rng(5)
    x = rng.standard_normal(100)
    X = np.column_stack([np.ones(100), x, 2.0 * x])
    with pytest.raises(SingularMatrixError, match="rank deficient"):
        vcov_from_gram(X.T @ X, 1.0)
