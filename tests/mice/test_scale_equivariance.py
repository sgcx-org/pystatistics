"""Scale equivariance of the MICE conditional models.

Rescaling a predictor column ``x_c -> a_c x_c`` (a_c > 0) must rescale its
coefficient by ``1/a_c`` and leave every fitted value — and therefore every
imputation — unchanged. Versions up to 7.0.0 broke this: the Gaussian draw used
a scalar ridge ``rho * mean(diag(X'X))``, and the discrete models an analogous
scalar slope penalty, both set by the largest-scale column. The linear draw now
uses the per-coefficient ridge ``rho * Diag(X'X)`` (methods/_ridge.py) and the
discrete models a Normal(0, 2.5^2) slope prior on Gelman et al. (2008) units
(methods/_glm_prior.py).
"""

import numpy as np
import pytest

from pystatistics.mice.methods._glm_prior import (
    PRIOR_SCALE,
    slope_prior_precision,
    slope_units,
)
from pystatistics.mice.methods._linreg import bayes_linreg_draw
from pystatistics.mice.methods import _ridge
from pystatistics.mice.methods._ridge import column_sumsq_safe, safe_sumsq
from pystatistics.mice.methods.logreg import LogregMethod, _fit_logistic
from pystatistics.mice.methods.norm import NormMethod
from pystatistics.mice.methods.pmm import PMMMethod
from pystatistics.mice.methods.polr import PolrMethod, _penalised_fit
from pystatistics.mice.methods.polyreg import PolyregMethod, _fit_multinomial

# Column scales spanning six orders of magnitude.
_SCALES = np.array([1e-3, 1e-1, 1.0, 1e2, 1e3])


def _gaussian(seed=0, n=1000):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5))
    y = -2.5 + X @ np.array([1.0, -0.9, 0.8, -0.7, 0.6]) + rng.standard_normal(n)
    return X, y


def _binary(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5))
    eta = -0.5 + X @ np.array([0.8, -0.6, 0.4, 0.3, -0.2])
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-eta))).astype(np.intp)
    return X, y


def _nominal(seed=0, n=1500, K=3):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5))
    logits = np.column_stack([0.8 * X[:, 0] - 0.3 * X[:, 1],
                              -0.5 * X[:, 0] + 0.6 * X[:, 2], np.zeros(n)])
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(K, p=pi) for pi in p], dtype=np.intp)
    return X, y, K


def _ordinal(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5))
    eta = X @ np.array([0.9, -0.5, 0.3, 0.2, -0.4])
    cum = 1.0 / (1.0 + np.exp(-(np.array([-1.0, 0.2, 1.1])[None, :] - eta[:, None])))
    y = (rng.uniform(size=n)[:, None] > cum).sum(axis=1).astype(np.intp)
    return X, y


# ------------------------------------------------------------------ linear draw

class TestLinearDrawEquivariance:
    def test_coefficients_rescale_exactly(self):
        X, y = _gaussian()
        a = bayes_linreg_draw(y, X, np.random.default_rng(5))
        b = bayes_linreg_draw(y, X * _SCALES, np.random.default_rng(5))
        D = np.r_[1.0, _SCALES]
        np.testing.assert_allclose(b.beta_hat * D, a.beta_hat, rtol=1e-10)
        np.testing.assert_allclose(b.beta_draw * D, a.beta_draw, rtol=1e-10)
        assert b.sigma_draw == pytest.approx(a.sigma_draw, rel=1e-12)

    def test_fitted_values_unchanged(self):
        X, y = _gaussian()
        a = bayes_linreg_draw(y, X, np.random.default_rng(5))
        b = bayes_linreg_draw(y, X * _SCALES, np.random.default_rng(5))
        np.testing.assert_allclose(b.predict_draw(X * _SCALES), a.predict_draw(X),
                                   rtol=0, atol=1e-10)

    @pytest.mark.parametrize("method", [NormMethod(), PMMMethod()])
    def test_imputations_unchanged(self, method):
        X, y = _gaussian()
        obs, mis = slice(0, 700), slice(700, None)
        a = method.impute(y[obs], X[obs], X[mis], np.random.default_rng(3))
        b = method.impute(y[obs], X[obs] * _SCALES, X[mis] * _SCALES,
                          np.random.default_rng(3))
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-9)

    def test_scaled_design_matches_least_squares(self):
        """The 7.0.0 failure mode: on a scale-heterogeneous design the scalar
        ridge shrank the intercept from -2.5 to ~0. Now the point estimate is
        least squares up to the O(rho) ridge."""
        X, y = _gaussian()
        Xs = X * _SCALES
        b = bayes_linreg_draw(y, Xs, np.random.default_rng(0))
        ols = np.linalg.lstsq(np.c_[np.ones(len(y)), Xs], y, rcond=None)[0]
        np.testing.assert_allclose(b.beta_hat, ols, rtol=1e-3)
        assert b.beta_hat[0] == pytest.approx(-2.5, abs=0.1)

    def test_zero_column_stays_finite(self):
        X, y = _gaussian()
        X = np.c_[X, np.zeros(len(y))]
        b = bayes_linreg_draw(y, X, np.random.default_rng(0))
        assert np.all(np.isfinite(b.beta_hat)) and np.all(np.isfinite(b.beta_draw))
        assert b.beta_hat[-1] == 0.0

    def test_nonpositive_ridge_rejected(self):
        X, y = _gaussian(n=50)
        with pytest.raises(ValueError, match="ridge must be > 0"):
            bayes_linreg_draw(y, X, np.random.default_rng(0), ridge=0.0)


class TestColumnSumsq:
    def test_values_and_zero_fallback(self):
        X = np.array([[1.0, 0.0, 2.0], [3.0, 0.0, 0.0]])
        np.testing.assert_allclose(column_sumsq_safe(X), [10.0, 14.0 / 3.0, 4.0])

    def test_rejects_non_2d(self):
        with pytest.raises(ValueError, match="2-D"):
            column_sumsq_safe(np.ones(3))

    def test_safe_sumsq_matches_column_sumsq(self):
        X = np.array([[1.0, 0.0, 2.0], [3.0, 0.0, 0.0]])
        np.testing.assert_array_equal(safe_sumsq(np.diag(X.T @ X)),
                                      column_sumsq_safe(X))

    def test_safe_sumsq_floor_empty_and_shape(self):
        np.testing.assert_array_equal(safe_sumsq(np.zeros(2), floor=0.5), [0.5, 0.5])
        assert safe_sumsq(np.zeros(0)).shape == (0,)
        with pytest.raises(ValueError, match="1-D"):
            safe_sumsq(np.ones((2, 2)))


class TestLinearDrawUsesGramDiagonal:
    """The ridge scale ``d_c`` is ``diag(X'X)``, already formed by the draw.
    8.2.0 recomputed it with a second pass over ``X`` (``column_sumsq_safe``),
    which cost 25-41% of every draw and slowed the CPU backend 8-13%."""

    def test_draw_does_not_recompute_column_sumsq(self, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("column_sumsq_safe called on the draw hot path")

        monkeypatch.setattr(_ridge, "column_sumsq_safe", boom)
        X, y = _gaussian(n=200)
        bayes_linreg_draw(y, X * _SCALES, np.random.default_rng(0))

    def test_draw_matches_explicit_sumsq_reference(self):
        X, y = _gaussian(n=300)
        Xs = X * _SCALES
        Xa = np.c_[np.ones(len(y)), Xs]
        s = 1.0 / np.sqrt(column_sumsq_safe(Xa))
        Gt = s[:, None] * (Xa.T @ Xa) * s[None, :] + 1e-5 * np.eye(Xa.shape[1])
        ref = s * (np.linalg.inv(Gt) @ (s * (Xa.T @ y)))
        b = bayes_linreg_draw(y, Xs, np.random.default_rng(0))
        np.testing.assert_allclose(b.beta_hat, ref, rtol=1e-10)


# ------------------------------------------------------------------ slope prior

class TestSlopePrior:
    def test_units(self):
        rng = np.random.default_rng(0)
        cont = rng.standard_normal(500)
        dummy = (rng.random(500) < 0.03).astype(float)
        coded = np.where(dummy > 0, 7.0, 2.0)        # two-valued, range 5
        const = np.full(500, 4.0)
        X = np.column_stack([cont, dummy, coded, const])
        u = slope_units(X)
        assert u[0] == pytest.approx(2.0 * cont.std(ddof=1))
        assert u[1] == 1.0 and u[2] == 5.0 and u[3] == 1.0

    def test_rare_dummy_gets_fixed_strength(self):
        """The separation-safety property: a 0/1 dummy gets 1/tau^2 however
        rare it is (a sum-of-squares penalty would vanish)."""
        dummy = np.zeros((2000, 1))
        dummy[:3] = 1.0
        assert slope_prior_precision(dummy)[0] == pytest.approx(1.0 / PRIOR_SCALE**2)

    def test_units_equivariant(self):
        rng = np.random.default_rng(1)
        X = np.c_[rng.standard_normal((300, 2)), (rng.random(300) < 0.4)]
        np.testing.assert_allclose(slope_units(X * [3.0, 1e-4, 9.0]),
                                   slope_units(X) * [3.0, 1e-4, 9.0], rtol=1e-12)

    def test_invalid_inputs(self):
        with pytest.raises(ValueError, match="2-D"):
            slope_units(np.ones(4))
        with pytest.raises(ValueError, match="tau must be > 0"):
            slope_prior_precision(np.ones((4, 1)), tau=0.0)

    def test_empty(self):
        assert slope_units(np.ones((0, 2))).tolist() == [1.0, 1.0]
        assert slope_units(np.ones((5, 0))).shape == (0,)


# ------------------------------------------------------------- discrete models

class TestDiscreteModelEquivariance:
    def test_logreg_coefficients_rescale(self):
        X, y = _binary()
        b0, _ = _fit_logistic(y.astype(float), X)
        b1, _ = _fit_logistic(y.astype(float), X * _SCALES)
        np.testing.assert_allclose(b1 * np.r_[1.0, _SCALES], b0, rtol=1e-6, atol=1e-9)

    def test_polyreg_coefficients_rescale(self):
        X, y, K = _nominal()
        Xa0 = np.c_[np.ones(len(y)), X]
        Xa1 = np.c_[np.ones(len(y)), X * _SCALES]
        c0, _ = _fit_multinomial(y, Xa0, K)
        c1, _ = _fit_multinomial(y, Xa1, K)
        np.testing.assert_allclose(c1 * np.r_[1.0, _SCALES][None, :], c0,
                                   rtol=1e-6, atol=1e-9)

    def test_polr_coefficients_rescale(self):
        X, y = _ordinal()
        f0 = _penalised_fit(y, X)
        f1 = _penalised_fit(y, X * _SCALES)
        np.testing.assert_allclose(f1.coefficients * _SCALES, f0.coefficients,
                                   rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(f1.threshold_values, f0.threshold_values,
                                   rtol=1e-4, atol=1e-6)

    @pytest.mark.parametrize("method,data", [
        (LogregMethod(), "binary"), (PolyregMethod(), "nominal"),
        (PolrMethod(), "ordinal"),
    ])
    def test_imputations_unchanged(self, method, data):
        if data == "binary":
            X, y = _binary()
        elif data == "nominal":
            X, y, _ = _nominal()
        else:
            X, y = _ordinal()
        obs, mis = slice(0, 1000), slice(1000, None)
        a = method.impute(y[obs], X[obs], X[mis], np.random.default_rng(4))
        b = method.impute(y[obs], X[obs] * _SCALES, X[mis] * _SCALES,
                          np.random.default_rng(4))
        assert np.mean(a == b) > 0.99


class TestTorchMirrors:
    torch = pytest.importorskip("torch")

    def test_slope_units_match_cpu(self):
        import torch
        from pystatistics.mice.backends._gpu_glm_prior import slope_units_t

        rng = np.random.default_rng(2)
        X = np.c_[rng.standard_normal((400, 2)), (rng.random(400) < 0.1),
                  np.full(400, 3.0)]
        t = slope_units_t(torch.tensor(X)[None].repeat(3, 1, 1))
        for k in range(3):
            np.testing.assert_allclose(t[k].numpy(), slope_units(X), rtol=1e-12)

    def test_batched_linreg_equivariant_and_matches_ols(self):
        import torch
        from pystatistics.mice.backends._gpu_linreg import batched_bayes_linreg_draw

        X, y = _gaussian()
        Xs = X * _SCALES
        ols = np.linalg.lstsq(np.c_[np.ones(len(y)), Xs], y, rcond=None)[0]
        for dtype, tol in [(torch.float64, 1e-4), (torch.float32, 1e-3)]:
            Xt = torch.tensor(Xs, dtype=dtype)[None].repeat(2, 1, 1)
            yt = torch.tensor(y, dtype=dtype)[None].repeat(2, 1)
            r = batched_bayes_linreg_draw(yt, Xt, torch.Generator().manual_seed(0))
            np.testing.assert_allclose(r.beta_hat[0].double().numpy(), ols, rtol=tol)

    def test_safe_sumsq_t_matches_cpu(self):
        import torch
        from pystatistics.mice.backends._gpu_linreg import safe_sumsq_t

        d = np.array([[4.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
        t = safe_sumsq_t(torch.tensor(d), floor=0.5).numpy()
        np.testing.assert_array_equal(t[0], safe_sumsq(d[0]))
        assert np.all(t[1] > 0.0)

    def test_batched_linreg_zero_column_stays_finite(self):
        import torch
        from pystatistics.mice.backends._gpu_linreg import batched_bayes_linreg_draw

        X, y = _gaussian(n=200)
        X[:, -1] = 0.0
        Xt = torch.tensor(X)[None].repeat(2, 1, 1)
        yt = torch.tensor(y)[None].repeat(2, 1)
        r = batched_bayes_linreg_draw(yt, Xt, torch.Generator().manual_seed(0))
        assert torch.isfinite(r.beta_hat).all() and torch.isfinite(r.beta_draw).all()
        cpu = bayes_linreg_draw(y, X, np.random.default_rng(0))
        # The GPU Cholesky adds a 1e-8 relative jitter, hence rtol 1e-6.
        np.testing.assert_allclose(r.beta_hat[0].numpy(), cpu.beta_hat,
                                   rtol=1e-6, atol=1e-10)
