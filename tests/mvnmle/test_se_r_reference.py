"""Standard errors of the MVN MLE against R lavaan (observed information).

Fixture: ``references/se_lavaan_reference.json``, written by
``references/generate_se_fixtures.R`` (saturated lavaan model, missing='ml',
analytic observed information). Tolerances reflect optimizer tolerance on
both sides; the information formula itself agrees with an exact autodiff
Hessian to ~1e-11 when evaluated at a common point.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pystatistics.mvnmle import mlest

REFERENCE = Path(__file__).parent / "references" / "se_lavaan_reference.json"
DATASETS = ("apple", "missvals", "mar_scaled")


@pytest.fixture(scope="module")
def reference():
    with open(REFERENCE) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def fits(reference):
    out = {}
    for name in DATASETS:
        ref = reference[name]
        data = np.array(ref["data"], dtype=float)  # JSON null -> nan
        out[name] = mlest(data, names=ref["names"])
    return out


@pytest.mark.parametrize("name", DATASETS)
def test_parameter_order_matches_reference(reference, fits, name):
    assert fits[name].parameter_names == tuple(reference[name]["parameter_names"])


@pytest.mark.parametrize("name", DATASETS)
def test_estimates_match_lavaan(reference, fits, name):
    fit, ref = fits[name], reference[name]
    p = len(ref["names"])
    rows, cols = np.tril_indices(p)
    theta = np.r_[fit.muhat, fit.sigmahat[rows, cols]]
    np.testing.assert_allclose(theta, ref["estimates"], rtol=2e-4)


@pytest.mark.parametrize("name", DATASETS)
def test_standard_errors_match_lavaan(reference, fits, name):
    se = np.sqrt(np.diag(fits[name].vcov))
    np.testing.assert_allclose(se, reference[name]["standard_errors"], rtol=2e-4)


@pytest.mark.parametrize("name", DATASETS)
def test_correlation_standard_errors_match_lavaan(reference, fits, name):
    fit, ref = fits[name], reference[name]
    np.testing.assert_allclose(fit.correlation_matrix, ref["correlation"],
                               rtol=2e-4, atol=1e-8)
    np.testing.assert_allclose(fit.correlation_standard_errors,
                               ref["correlation_standard_errors"],
                               rtol=2e-4, atol=1e-10)
