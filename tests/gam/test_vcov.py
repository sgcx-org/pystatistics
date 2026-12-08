"""Coefficient covariance (``vcov``) of GAMSolution: mgcv's posterior ``Vp``.

R agreement: ``references/vcov_reference.json``, written by
``references/generate_vcov_fixtures.R`` (``vcov(gam)`` with mgcv's default
``freq = FALSE``, i.e. ``Vp``, for Gaussian, Poisson and binomial GAMs with
two ``cr`` smooths, REML). The covariance formula is compared at mgcv's
selected smoothing parameters, then end to end with PyStatistics' own REML
selection. Contract checks: mgcv-style labels, symmetry,
``standard_errors == sqrt(diag(vcov))`` exactly, loud failure when rank
deficient.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pystatistics.core.exceptions import SingularMatrixError
from pystatistics.gam import gam, s

REFERENCE = Path(__file__).parent / "references" / "vcov_reference.json"
CASES = ("gaussian", "poisson", "binomial")


@pytest.fixture(scope="module")
def reference():
    with open(REFERENCE) as f:
        return json.load(f)


def _fit(ref, family, **kwargs):
    k1, k2 = ref["k"]
    return gam(
        np.asarray(ref["y"], dtype=float), np.asarray(ref["X"], dtype=float),
        smooths=[s("x1", k=k1, bs="cr"), s("x2", k=k2, bs="cr")],
        smooth_data={"x1": np.asarray(ref["x1"]), "x2": np.asarray(ref["x2"])},
        family=family, names=ref["param_names"], **kwargs,
    )


@pytest.fixture(scope="module")
def fits_at_mgcv_sp(reference):
    return {c: _fit(reference[c], c, sp=reference[c]["sp"]) for c in CASES}


@pytest.mark.parametrize("case", CASES)
def test_vcov_matches_mgcv_vp_at_same_sp(reference, fits_at_mgcv_sp, case):
    ref, sol = reference[case], fits_at_mgcv_sp[case]
    np.testing.assert_allclose(sol.coefficients, ref["coefficients"],
                               rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(sol.vcov, np.asarray(ref["vcov"]),
                               rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_vcov_matches_mgcv_end_to_end(reference, case):
    ref = reference[case]
    sol = _fit(ref, case, method="REML")
    V_ref = np.asarray(ref["vcov"])
    if case == "poisson":
        # x2 has no effect on the Poisson response: REML shrinks s(x2) to a
        # straight line (edf ~ 1) and its criterion is flat in that sp, so
        # mgcv and PyStatistics stop at different, equally valid, very large
        # sp (~1e7 vs ~1e8) and the s(x2) block differs by a few percent.
        # Compare the parametric and s(x1) blocks, which are pinned.
        start, _ = next(i.coef_indices for i in sol.smooth_terms
                        if i.term_name == "s(x2)")
        V_ref = V_ref[:start, :start]
        V = sol.vcov[:start, :start]
    else:
        V = sol.vcov
    # REML stops at a tolerance on both sides; judge the difference on the
    # correlation scale, |dV_ij| / sqrt(V_ii V_jj), since tiny off-diagonal
    # covariances carry no relative precision of their own.
    d = np.sqrt(np.diag(V_ref))
    np.testing.assert_allclose(np.diag(V), np.diag(V_ref), rtol=1e-4)
    assert np.max(np.abs(V - V_ref) / np.outer(d, d)) < 1e-4


@pytest.mark.parametrize("case", CASES)
def test_vcov_contract(reference, fits_at_mgcv_sp, case):
    sol = fits_at_mgcv_sp[case]
    vcov = sol.vcov
    p = len(sol.coefficients)
    assert vcov.shape == (p, p)
    assert sol.parameter_names == tuple(reference[case]["names"])
    assert sol.parameter_names[:2] == tuple(sol.coef)
    np.testing.assert_array_equal(vcov, vcov.T)
    np.testing.assert_array_equal(sol.standard_errors, np.sqrt(np.diag(vcov)))
    np.testing.assert_array_equal(vcov, sol.covariance)


def test_rank_deficient_raises(reference, fits_at_mgcv_sp):
    from pystatistics.core.result import Result
    from pystatistics.gam.solution import GAMSolution
    sol = fits_at_mgcv_sp["gaussian"]
    res = sol._result
    info = dict(res.info, rank=len(sol.coefficients) - 1)
    bad = GAMSolution(
        Result(params=res.params, info=info, timing=res.timing,
               backend_name=res.backend_name, warnings=res.warnings),
        sol.smooth_terms, _names=sol._names,
    )
    with pytest.raises(SingularMatrixError, match="rank deficient"):
        bad.vcov
