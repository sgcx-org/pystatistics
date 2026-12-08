"""Observed information, standard errors and confidence intervals of MVN MLE."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pystatistics.core.exceptions import (
    ConvergenceError,
    NumericalError,
    ValidationError,
)
from pystatistics.mvnmle import datasets, mlest
from pystatistics.mvnmle._inference import (
    correlation_standard_errors,
    invert_information,
)
from pystatistics.mvnmle._information import observed_information, vech_index


def _incomplete_sample(seed=0, n=60, p=3, rate=0.25):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(p, p))
    sigma = a @ a.T + p * np.eye(p)
    mu = rng.normal(size=p)
    X = rng.multivariate_normal(mu, sigma, size=n)
    X[rng.random((n, p)) < rate] = np.nan
    return X[~np.all(np.isnan(X), axis=1)], mu, sigma


def _loglik(X, theta, p):
    mu = theta[:p]
    sigma = np.zeros((p, p))
    rows, cols = np.tril_indices(p)
    sigma[rows, cols] = theta[p:]
    sigma[cols, rows] = theta[p:]
    total = 0.0
    for row in X:
        o = ~np.isnan(row)
        total += multivariate_normal.logpdf(row[o], mu[o], sigma[np.ix_(o, o)])
    return total


class TestObservedInformation:
    def test_matches_finite_difference_hessian(self):
        # Away from the MLE, so the mean-covariance cross terms are exercised.
        X, mu, sigma = _incomplete_sample()
        p = mu.size
        rows, cols = np.tril_indices(p)
        theta = np.concatenate([mu, sigma[rows, cols]])
        info = observed_information(X, mu, sigma)
        q, h = theta.size, 1e-4
        hess = np.zeros((q, q))
        for a in range(q):
            for b in range(a, q):
                ea, eb = np.eye(q)[a] * h, np.eye(q)[b] * h
                hess[a, b] = hess[b, a] = (
                    _loglik(X, theta + ea + eb, p) - _loglik(X, theta + ea - eb, p)
                    - _loglik(X, theta - ea + eb, p) + _loglik(X, theta - ea - eb, p)
                ) / (4 * h * h)
        np.testing.assert_allclose(info, -hess, atol=1e-4 * np.max(np.abs(hess)))

    def test_symmetric_and_positive_definite_at_mle(self):
        res = mlest(datasets.missvals)
        info = observed_information(res._design.data, res.muhat, res.sigmahat)
        np.testing.assert_array_equal(info, info.T)
        assert np.all(np.linalg.eigvalsh(info) > 0)

    def test_complete_data_mean_block_is_n_sigma_inverse(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(50, 3))
        mu, sigma = X.mean(0), np.cov(X.T, bias=True)
        info = observed_information(X, mu, sigma)
        np.testing.assert_allclose(info[:3, :3], 50 * np.linalg.inv(sigma), rtol=1e-10)
        # complete data at the MLE: means and covariances are orthogonal
        np.testing.assert_allclose(info[:3, 3:], 0.0, atol=1e-9)

    def test_shape_mismatch_raises(self):
        X, mu, sigma = _incomplete_sample()
        with pytest.raises(ValidationError):
            observed_information(X, mu[:2], sigma)

    def test_non_positive_definite_block_raises(self):
        X, mu, _ = _incomplete_sample()
        with pytest.raises(NumericalError):
            observed_information(X, mu, -np.eye(mu.size))


class TestVcov:
    def test_vcov_is_inverse_information(self):
        res = mlest(datasets.missvals)
        info = observed_information(res._design.data, res.muhat, res.sigmahat)
        np.testing.assert_allclose(res.vcov @ info, np.eye(info.shape[0]), atol=1e-6)
        assert res.vcov.shape == (len(res.parameter_names),) * 2

    def test_vcov_is_cached(self):
        res = mlest(datasets.apple)
        assert res.vcov is res.vcov

    def test_non_converged_fit_refuses(self):
        with pytest.warns(Warning):
            res = mlest(datasets.missvals, max_iter=2)
        with pytest.raises(ConvergenceError, match="converged fit"):
            res.vcov

    def test_indefinite_information_raises(self):
        with pytest.raises(NumericalError, match="not positive definite"):
            invert_information(np.diag([1.0, -1.0]))

    def test_complete_data_mean_se_is_sd_over_root_n(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(200, 2)) * [1.0, 30.0]
        res = mlest(X)
        np.testing.assert_allclose(res.standard_errors, res.standard_deviations / np.sqrt(200),
                                   rtol=1e-4)


class TestDerivedErrors:
    def test_correlation_se_matches_numerical_delta_method(self):
        res = mlest(datasets.missvals)
        p, sigma, vcov = res._design.p, res.sigmahat, res.vcov
        vidx = vech_index(p) + p
        se = correlation_standard_errors(sigma, vcov)
        i, j, h = 2, 0, 1e-6
        pos = [vidx[i, j], vidx[i, i], vidx[j, j]]

        def r(s_ij, s_ii, s_jj):
            return s_ij / np.sqrt(s_ii * s_jj)
        x0 = np.array([sigma[i, j], sigma[i, i], sigma[j, j]])
        grad = np.array([(r(*(x0 + h * e)) - r(*(x0 - h * e))) / (2 * h) for e in np.eye(3)])
        expected = np.sqrt(grad @ vcov[np.ix_(pos, pos)] @ grad)
        np.testing.assert_allclose(se[i, j], expected, rtol=1e-5)
        assert se[j, i] == se[i, j] and se[i, i] == 0.0

    def test_sd_se_is_variance_se_over_two_sd(self):
        res = mlest(datasets.missvals)
        np.testing.assert_allclose(
            res.sd_standard_errors,
            np.diag(res.covariance_standard_errors) / (2 * res.standard_deviations))


class TestIntervals:
    def test_intervals_contain_estimates_and_respect_ranges(self):
        res = mlest(datasets.missvals)
        assert np.all((res.conf_int[:, 0] < res.muhat) & (res.muhat < res.conf_int[:, 1]))
        assert np.all(res.sd_conf_int[:, 0] > 0)
        ci = res.correlation_conf_int
        assert np.all((ci >= -1) & (ci <= 1))
        np.testing.assert_array_equal(ci[np.eye(res._design.p, dtype=bool)], 1.0)

    def test_conf_level_controls_width(self):
        wide = mlest(datasets.missvals, conf_level=0.99).conf_int
        narrow = mlest(datasets.missvals, conf_level=0.80).conf_int
        assert np.all(np.diff(wide, axis=1) > np.diff(narrow, axis=1))

    @pytest.mark.parametrize("bad", [0.0, 1.0, 1.5, -0.2, "0.95"])
    def test_invalid_conf_level_raises(self, bad):
        with pytest.raises(ValidationError, match="conf_level"):
            mlest(datasets.apple, conf_level=bad)

    def test_coverage_under_mar(self):
        """95% intervals cover near 95% under MAR missingness (seeded)."""
        rng = np.random.default_rng(7)
        mu = np.array([1.0, -2.0])
        sd = np.array([1.0, 10.0])
        sigma = np.array([[1.0, 0.5], [0.5, 1.0]]) * np.outer(sd, sd)
        hits_mean = hits_r = 0
        reps = 200
        for _ in range(reps):
            X = rng.multivariate_normal(mu, sigma, size=200)
            # missingness of x1 depends on the observed x0 (MAR, not MCAR)
            X[rng.random(200) < 0.6 / (1 + np.exp(-2 * (X[:, 0] - 1))), 1] = np.nan
            res = mlest(X)
            ci = res.conf_int
            hits_mean += np.sum((ci[:, 0] <= mu) & (mu <= ci[:, 1]))
            rci = res.correlation_conf_int[1, 0]
            hits_r += rci[0] <= 0.5 <= rci[1]
        assert 0.91 <= hits_mean / (2 * reps) <= 0.99
        assert 0.90 <= hits_r / reps <= 0.99
