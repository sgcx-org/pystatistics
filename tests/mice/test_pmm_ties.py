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
