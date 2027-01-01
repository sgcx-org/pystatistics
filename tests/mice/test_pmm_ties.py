"""PMM donor matching when predictions are tied.

Contract, for every matcher: a donor is one of the ``k`` nearest with ties in
distance broken uniformly at random, separately for each missing value. The
reference is a brute-force implementation of that definition. Frequency checks
use fixed seeds and a tolerance of about five standard errors.
"""

import numpy as np
import pytest

from pystatistics.core.exceptions import NumericalError
from pystatistics.mice.methods._linreg import bayes_linreg_draw
from pystatistics.mice.methods.pmm import PMMMethod, _match_donors

DRAWS = 20_000


def _torch_device_available(name):
    try:
        import torch
    except ImportError:
        return False
    if name == "mps":
        return torch.backends.mps.is_available()
    if name == "cuda":
        return torch.cuda.is_available()
    return True


BACKENDS = [
    "numpy",
    *(
        pytest.param(
            f"torch-{d}",
            marks=pytest.mark.skipif(
                not _torch_device_available(d), reason=f"torch {d} not available"
            ),
        )
        for d in ("cpu", "mps", "cuda")
    ),
]


@pytest.fixture(params=BACKENDS)
def match(request):
    """``match(yhat_mis, yhat_obs, donors, seed) -> donor indices``."""
    if request.param == "numpy":
        return lambda mis, obs, donors, seed: _match_donors(
            np.asarray(mis, float), np.asarray(obs, float), donors,
            np.random.default_rng(seed),
        )
    import torch

    from pystatistics.mice.backends._gpu_methods import _match_donors_windowed

    device = request.param.split("-")[1]

    def run(mis, obs, donors, seed):
        gen = torch.Generator(device=device).manual_seed(seed)
        as_batch = lambda v: torch.tensor(  # noqa: E731
            np.array(v), dtype=torch.float32, device=device
        )[None]
        return _match_donors_windowed(as_batch(mis), as_batch(obs), donors, gen)[
            0
        ].cpu().numpy()

    return run


def _freq(match, query, obs, donors=5, seed=0):
    idx = match(np.full(DRAWS, query), obs, donors, seed)
    return np.bincount(idx, minlength=len(obs)) / DRAWS


def _exact_prob(query, obs, k):
    """Selection probabilities under uniform random tie-breaking."""
    dist = np.abs(np.asarray(obs, float) - query)
    k = min(k, len(dist))
    prob = np.zeros(len(dist))
    for d in np.unique(dist):
        at, closer = dist == d, np.sum(dist < d)
        prob[at] = np.clip(k - closer, 0, at.sum()) / at.sum() / k
    return prob


def _tol(prob):
    return 5 * np.sqrt(np.max(prob * (1 - prob)) / DRAWS) + 1e-12


class TestTiedDonorsUniform:
    @pytest.mark.parametrize("query", [-0.25, 0.0, 0.25])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_all_tied_donors_equally_likely(self, match, query, reverse):
        # 20 tied donors, k=5: every one must be drawn, whichever side of the
        # tied run the query falls on and whatever the row order.
        obs = np.repeat([0.0, 1.0], 20)
        if reverse:
            obs = obs[::-1]
        prob = np.where(obs == 0.0, 1 / 20, 0.0)
        np.testing.assert_allclose(_freq(match, query, obs), prob, atol=_tol(prob))

    def test_long_run(self, match):
        # A run far longer than the search window.
        obs = np.r_[np.zeros(3000), np.ones(3000)]
        idx = match(np.full(60_000, 0.1), obs, 5, 0)
        assert idx.max() < 3000
        counts = np.bincount(idx // 300, minlength=10) / 60_000
        np.testing.assert_allclose(counts, 0.1, atol=5 * np.sqrt(0.09 / 60_000))


class TestMatchesExactProbabilities:
    OBS = np.array([0, 2, 0, 1, 1, 3, 1, 0, 1, 2, 5, 5], dtype=float)

    @pytest.mark.parametrize("donors", [1, 3, 5, 50])
    @pytest.mark.parametrize(
        "query", [-1.0, 0.0, 0.5, 1.0, 1.5, 2.25, 4.0, 9.0]
    )
    def test_partial_and_two_sided_ties(self, match, query, donors):
        # 0.5, 1.5 and 4.0 are equidistant from runs on both sides.
        prob = _exact_prob(query, self.OBS, donors)
        np.testing.assert_allclose(
            _freq(match, query, self.OBS, donors), prob, atol=_tol(prob)
        )

    def test_untied_donors(self, match):
        obs = np.random.default_rng(1).normal(size=40)
        prob = _exact_prob(0.3, obs, 5)
        np.testing.assert_allclose(_freq(match, 0.3, obs), prob, atol=_tol(prob))

    def test_all_donors_identical(self, match):
        prob = np.full(12, 1 / 12)
        np.testing.assert_allclose(
            _freq(match, 3.0, np.full(12, 1.5)), prob, atol=_tol(prob)
        )

    def test_tie_just_outside_window(self, match):
        # The farthest of the k nearest sits at the window's edge, and the donor
        # tied with it is just past the edge.
        obs = np.array([0, 0, 1, 2, 3, 4, 20, 21, 22, 23, 24, 25], dtype=float)
        prob = _exact_prob(4.25, obs, 5)
        assert prob[0] == prob[1] == 0.1
        np.testing.assert_allclose(_freq(match, 4.25, obs), prob, atol=_tol(prob))

    def test_mixed_queries_in_one_call(self, match):
        # Rows with different tie structure must not interfere.
        queries = [0.0, 0.5, 2.25, 9.0]
        idx = match(np.tile(queries, DRAWS), self.OBS, 5, 3).reshape(DRAWS, -1)
        for j, q in enumerate(queries):
            prob = _exact_prob(q, self.OBS, 5)
            freq = np.bincount(idx[:, j], minlength=len(self.OBS)) / DRAWS
            np.testing.assert_allclose(freq, prob, atol=_tol(prob))


class TestCpuDetails:
    def test_untied_data_uses_no_extra_randomness(self):
        data = np.random.default_rng(0)
        obs, mis = data.normal(size=100), data.normal(size=30)
        used, expected = np.random.default_rng(5), np.random.default_rng(5)
        _match_donors(mis, obs, 5, used)
        expected.integers(0, 5, size=30)
        assert used.bit_generator.state == expected.bit_generator.state

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    @pytest.mark.parametrize("where", ["obs", "mis"])
    def test_non_finite_prediction_raises(self, bad, where):
        obs, mis = np.arange(10.0), np.arange(3.0)
        (obs if where == "obs" else mis)[1] = bad
        with pytest.raises(NumericalError, match="non-finite predicted values"):
            _match_donors(mis, obs, 5, np.random.default_rng(0))

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_identical_rows_predict_identically(self, order):
        # Rounding must not depend on row position, or ties go undetected.
        rng = np.random.default_rng(0)
        group = rng.integers(0, 8, 2003)
        X = np.array(rng.normal(size=(8, 12))[group], order=order)
        draw = bayes_linreg_draw(rng.normal(size=2003), X, rng)
        for pred in (draw.predict_hat(X), draw.predict_draw(X)):
            assert len(np.unique(pred)) == 8

    def test_predictions_equal_matrix_product(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 4))
        draw = bayes_linreg_draw(rng.normal(size=50), X, rng)
        np.testing.assert_allclose(
            draw.predict_hat(X), draw.beta_hat[0] + X @ draw.beta_hat[1:], rtol=1e-12
        )


class TestImputeIgnoresRowOrder:
    @pytest.mark.parametrize(
        "device",
        [None] + [p for p in BACKENDS if p != "numpy"],
    )
    def test_reversed_rows(self, device):
        # Binary predictor, outcome sorted within group: the imputed mean must
        # track the group mean (9.5) in either row order.
        x = np.repeat([0.0, 1.0], 20)
        y = np.r_[np.arange(20.0), 100 + np.arange(20.0)]
        n_mis = 4000
        for rows in (slice(None), slice(None, None, -1)):
            yo, xo = y[rows].copy(), x[rows].copy()[:, None]
            xm = np.zeros((n_mis, 1))
            if device is None:
                out = PMMMethod().impute(yo, xo, xm, np.random.default_rng(0))
            else:
                import torch

                from pystatistics.mice.backends._gpu_methods import gpu_pmm_impute

                dev = device.split("-")[1]
                gen = torch.Generator(device=dev).manual_seed(0)
                t = lambda a, dev=dev: torch.tensor(  # noqa: E731
                    a, dtype=torch.float32, device=dev
                )[None]
                out = gpu_pmm_impute(t(yo), t(xo), t(xm), gen)[0].cpu().numpy()
            assert set(np.unique(out)) == set(np.arange(20.0))
            # sd of the donors is 5.77
            assert abs(out.mean() - 9.5) < 5 * 5.77 / np.sqrt(n_mis)


@pytest.mark.parametrize("device", [p for p in BACKENDS if p != "numpy"])
class TestTorchTieSpans:
    """The device-specific span lookup against the scan-based reference."""

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("step", [None, 1.0, 0.01])
    def test_same_spans_as_scan(self, device, dtype, step):
        import torch

        from pystatistics.mice.backends._gpu_methods import (
            _tie_runs,
            _tie_span_lookup,
        )

        dev = device.split("-")[1]
        if dev == "mps" and dtype == "float64":
            pytest.skip("MPS has no float64")
        obs = np.random.default_rng(0).normal(size=(3, 2000))
        if step is not None:
            obs = np.round(obs / step) * step                    # includes -0.0
        sorted_obs = torch.sort(
            torch.tensor(obs, dtype=getattr(torch, dtype), device=dev), dim=1
        ).values
        idx = torch.arange(2000, device=dev).expand(3, -1)
        lo, hi = _tie_span_lookup(sorted_obs)(idx, sorted_obs)
        run, bounds = _tie_runs(sorted_obs)
        assert torch.equal(lo, bounds.gather(1, run))
        assert torch.equal(hi, bounds.gather(1, run + 1))

    def test_non_finite_predictions_stay_in_range(self, device):
        # An out-of-range index would abort the process on CUDA. The caller
        # masks these rows; other chains must be unaffected.
        import torch

        from pystatistics.mice.backends._gpu_methods import _match_donors_windowed

        dev = device.split("-")[1]
        rng = np.random.default_rng(0)
        obs, mis = rng.normal(size=(4, 500)), rng.normal(size=(4, 100))
        bad_obs, bad_mis = obs.copy(), mis.copy()
        bad_obs[0] = np.nan
        bad_obs[1, 7] = np.nan
        bad_mis[2, 3:6] = np.nan, np.inf, -np.inf

        def run(mis, obs):
            gen = torch.Generator(device=dev).manual_seed(0)
            t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
            return _match_donors_windowed(t(mis), t(obs), 5, gen).cpu().numpy()

        got, clean = run(bad_mis, bad_obs), run(mis, obs)
        assert ((got >= 0) & (got < 500)).all()
        unaffected = np.isfinite(bad_mis[2:])
        np.testing.assert_array_equal(got[2:][unaffected], clean[2:][unaffected])
