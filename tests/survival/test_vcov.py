"""Coefficient covariance (``vcov``) of CoxSolution.

R agreement: ``references/vcov_reference.json``, written by
``references/generate_vcov_fixtures.R`` (``vcov(coxph)`` with Efron and
Breslow ties, strata, robust and clustered sandwich variance, and
counting-process data). Contract checks: labels, symmetry,
``standard_errors == sqrt(diag(vcov))`` exactly, and loud failure where no
covariance exists.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pystatistics.core.exceptions import SingularMatrixError
from pystatistics.survival import coxph

REFERENCE = Path(__file__).parent / "references" / "vcov_reference.json"
CASES = ("efron", "breslow", "stratified", "robust", "cluster", "counting")


@pytest.fixture(scope="module")
def reference():
    with open(REFERENCE) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def fits(reference):
    out = {}
    for case in CASES:
        ref = reference[case]
        kwargs = {"names": ref["names"], "ties": ref["ties"], "tol": 1e-12,
                  "max_iter": 50}
        for key in ("strata", "start", "cluster"):
            if ref[key] is not None:
                kwargs[key] = np.asarray(ref[key])
        if ref["robust"] and ref["cluster"] is None:
            kwargs["robust"] = True
        out[case] = coxph(np.asarray(ref["time"], dtype=float),
                          np.asarray(ref["event"], dtype=int),
                          np.asarray(ref["X"], dtype=float), **kwargs)
    return out


@pytest.mark.parametrize("case", CASES)
def test_vcov_matches_r(reference, fits, case):
    ref, sol = reference[case], fits[case]
    np.testing.assert_allclose(sol.coefficients, ref["coefficients"],
                               rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(sol.vcov, np.asarray(ref["vcov"]),
                               rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize("case", ("robust", "cluster"))
def test_naive_vcov_matches_r(reference, fits, case):
    ref, sol = reference[case], fits[case]
    np.testing.assert_allclose(sol.naive_vcov, np.asarray(ref["naive_vcov"]),
                               rtol=1e-8, atol=1e-14)
    np.testing.assert_array_equal(sol.naive_standard_errors,
                                  np.sqrt(np.diag(sol.naive_vcov)))


@pytest.mark.parametrize("case", CASES)
def test_vcov_contract(reference, fits, case):
    sol = fits[case]
    vcov = sol.vcov
    assert sol.parameter_names == tuple(reference[case]["names"])
    assert tuple(sol.coef) == sol.parameter_names
    assert vcov.shape == (3, 3)
    np.testing.assert_array_equal(vcov, vcov.T)
    np.testing.assert_array_equal(sol.standard_errors, np.sqrt(np.diag(vcov)))


def test_naive_vcov_is_vcov_when_not_robust(fits):
    sol = fits["efron"]
    np.testing.assert_array_equal(sol.naive_vcov, sol.vcov)


def test_default_labels():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    sol = coxph(rng.exponential(size=60), np.ones(60, dtype=int), X)
    assert sol.parameter_names == ("x0", "x1")


def test_no_events_raises():
    rng = np.random.default_rng(1)
    sol = coxph(rng.exponential(size=30), np.zeros(30, dtype=int),
                rng.normal(size=(30, 1)))
    with pytest.raises(SingularMatrixError, match="no events"):
        sol.vcov


def test_singular_information_raises():
    rng = np.random.default_rng(2)
    x = rng.normal(size=80)
    X = np.column_stack([x, 2.0 * x])          # perfectly collinear
    sol = coxph(rng.exponential(size=80), np.ones(80, dtype=int), X)
    with pytest.raises(SingularMatrixError):
        sol.vcov
