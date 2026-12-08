"""Internal column standardization of the iterative MVN MLE solvers, and the
non-convergence warning."""

import warnings

import numpy as np
import pytest

from pystatistics.core.exceptions import ConvergenceWarning
from pystatistics.mvnmle import datasets, mlest
from pystatistics.mvnmle._standardize import column_scaling


def _scale_disparate(seed=0, n=400):
    """Correlated MAR-ish data whose columns differ in scale by ~1e5."""
    rng = np.random.default_rng(seed)
    corr = np.array([[1.0, 0.5, 0.3, 0.2],
                     [0.5, 1.0, -0.4, 0.1],
                     [0.3, -0.4, 1.0, 0.25],
                     [0.2, 0.1, 0.25, 1.0]])
    sd = np.array([0.01, 1.0, 100.0, 1000.0])
    X = rng.multivariate_normal([0.0, 5.0, 200.0, -3000.0], corr * np.outer(sd, sd), size=n)
    X[rng.random(n) < 0.3, 1] = np.nan
    X[rng.random(n) < 0.2, 3] = np.nan
    return X


class TestEquivariance:
    @pytest.mark.parametrize("method", ["direct", "em"])
    def test_affine_rescaling_maps_estimates_exactly(self, method):
        X = datasets.missvals
        a = np.linspace(0.5, 50.0, X.shape[1])
        b = np.linspace(-10.0, 10.0, X.shape[1])
        base = mlest(X, method=method)
        moved = mlest(X * a + b, method=method)
        # Both fits see the same standardized data up to rounding; they agree
        # to optimizer tolerance (not bitwise: rounding perturbs the path).
        np.testing.assert_allclose(moved.muhat, base.muhat * a + b, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(moved.sigmahat, base.sigmahat * np.outer(a, a),
                                   rtol=1e-4, atol=1e-6)
        # loglik shifts by the Jacobian of the rescaling
        n_obs = (~np.isnan(X)).sum(axis=0)
        np.testing.assert_allclose(moved.loglik, base.loglik - np.sum(n_obs * np.log(a)),
                                   rtol=1e-8)

    def test_info_records_standardization(self):
        assert mlest(datasets.apple).info['standardized'] is True
        assert mlest(datasets.apple, method='em').info['standardized'] is True

    def test_monotone_closed_form_is_not_standardized(self):
        res = mlest(datasets.apple, method='monotone')
        assert 'standardized' not in res.info


class TestScaleDisparity:
    def test_default_fit_converges_on_disparate_scales(self):
        res = mlest(_scale_disparate())
        assert res.converged
        assert res.n_iter < 100

    def test_direct_and_em_agree(self):
        X = _scale_disparate(seed=3)
        d = mlest(X)
        e = mlest(X, method='em', tol=1e-8, max_iter=5000)
        sd = np.sqrt(np.diag(d.sigmahat))
        np.testing.assert_allclose(d.muhat / sd, e.muhat / sd, atol=1e-4)
        np.testing.assert_allclose(d.correlation_matrix, e.correlation_matrix, atol=1e-4)


class TestColumnScaling:
    def test_observed_moments(self):
        X = np.array([[1.0, np.nan], [3.0, 2.0], [np.nan, 6.0]])
        sc = column_scaling(X)
        np.testing.assert_allclose(sc.center, [2.0, 4.0])
        np.testing.assert_allclose(sc.scale, [1.0, 2.0])
        np.testing.assert_array_equal(sc.n_observed, [2, 2])

    def test_zero_spread_column_keeps_unit_scale(self):
        X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, np.nan]])
        sc = column_scaling(X)
        assert sc.scale[1] == 1.0


class TestConvergenceWarning:
    def test_non_converged_fit_warns(self):
        with pytest.warns(ConvergenceWarning, match="did not converge"):
            res = mlest(datasets.missvals, max_iter=2)
        assert not res.converged

    def test_em_non_converged_fit_warns(self):
        with pytest.warns(ConvergenceWarning):
            mlest(datasets.missvals, method='em', max_iter=2)

    def test_converged_fit_is_silent(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            assert mlest(datasets.apple).converged

    def test_warning_can_be_made_an_error(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            with pytest.raises(ConvergenceWarning):
                mlest(datasets.missvals, max_iter=2)
