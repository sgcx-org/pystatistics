"""Tests for the ``PYSTATISTICS_MICE_NAIVE`` ablation switches.

Each switch turns off one Apple-silicon workaround in the GPU MICE backend so
benchmarks can measure it. The parser is tested everywhere; the device paths
are tested on MPS (where the workarounds apply), and the ``sync`` switch, which
is device-agnostic, also on CPU tensors.
"""

import numpy as np
import pytest

from pystatistics.mice.backends._naive import ENV_VAR, SWITCHES, is_naive, naive_switches

torch = pytest.importorskip("torch")


def _mps_available() -> bool:
    return torch.backends.mps.is_available()


needs_mps = pytest.mark.skipif(not _mps_available(), reason="No MPS device available")


# ---------------------------------------------------------------- parsing


class TestParsing:
    def test_unset_is_empty(self, monkeypatch):
        monkeypatch.delenv(ENV_VAR, raising=False)
        assert naive_switches() == frozenset()
        assert not any(is_naive(s) for s in SWITCHES)

    def test_empty_string_is_empty(self, monkeypatch):
        monkeypatch.setenv(ENV_VAR, " , ")
        assert naive_switches() == frozenset()

    def test_list_with_spaces(self, monkeypatch):
        monkeypatch.setenv(ENV_VAR, " tri_solve , sync")
        assert naive_switches() == {"tri_solve", "sync"}
        assert is_naive("sync") and not is_naive("searchsorted")

    def test_all(self, monkeypatch):
        monkeypatch.setenv(ENV_VAR, "all")
        assert naive_switches() == SWITCHES

    def test_unknown_name_raises(self, monkeypatch):
        monkeypatch.setenv(ENV_VAR, "tri_solve,fast")
        with pytest.raises(ValueError, match="fast"):
            naive_switches()

    def test_is_naive_rejects_unknown_switch(self, monkeypatch):
        monkeypatch.delenv(ENV_VAR, raising=False)
        with pytest.raises(ValueError):
            is_naive("tri-solve")


# ---------------------------------------------------------------- sync


def _ridged_grams(device, m=6, n=50, p=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(m, n, p, generator=g, dtype=torch.float32)
    G = X.transpose(1, 2) @ X + 1e-3 * torch.eye(p)
    return G.to(device)


def _devices():
    return ["cpu", pytest.param("mps", marks=needs_mps)]


class TestSyncSwitch:
    @pytest.mark.parametrize("device", _devices())
    def test_factor_unchanged(self, monkeypatch, device):
        from pystatistics.mice.backends._gpu_linreg import _cholesky_ridged

        G = _ridged_grams(device)
        monkeypatch.delenv(ENV_VAR, raising=False)
        default = _cholesky_ridged(G).cpu()
        monkeypatch.setenv(ENV_VAR, "sync")
        naive = _cholesky_ridged(G).cpu()
        assert torch.equal(default, naive)

    @pytest.mark.parametrize("device", _devices())
    def test_degenerate_still_poisoned(self, monkeypatch, device):
        # A chain that cannot factor still gets the all-NaN factor, so the
        # backend's end-of-sweep guard catches it as before.
        from pystatistics.mice.backends._gpu_linreg import _cholesky_ridged

        G = _ridged_grams(device)
        G[0] = -torch.eye(G.shape[1], device=G.device) * 1e6
        monkeypatch.setenv(ENV_VAR, "sync")
        L = _cholesky_ridged(G).cpu()
        assert torch.isnan(L[0]).all()
        assert torch.isfinite(L[1:]).all()


# ---------------------------------------------------------------- MPS paths


@needs_mps
class TestTriSolveSwitch:
    def test_spd_apply_skips_series_and_agrees(self, monkeypatch):
        from pystatistics.mice.backends import _gpu_spd

        G = _ridged_grams("mps")
        L = torch.linalg.cholesky(G)
        B = torch.randn(G.shape[0], G.shape[1], 3).to("mps")

        monkeypatch.delenv(ENV_VAR, raising=False)
        default = _gpu_spd.solve_spd(L, B).cpu()

        calls = []
        real = _gpu_spd.batched_tri_inv_series
        monkeypatch.setattr(
            _gpu_spd, "batched_tri_inv_series",
            lambda L_: calls.append(1) or real(L_),
        )
        monkeypatch.setenv(ENV_VAR, "tri_solve")
        naive = _gpu_spd.solve_spd(L, B).cpu()
        naive_z = _gpu_spd.apply_inv_factor_T(L, B).cpu()

        assert calls == []
        np.testing.assert_allclose(naive.numpy(), default.numpy(), rtol=1e-3, atol=1e-5)
        expected_z = torch.linalg.solve_triangular(
            L.cpu().transpose(1, 2), B.cpu(), upper=True
        )
        np.testing.assert_allclose(naive_z.numpy(), expected_z.numpy(), rtol=1e-4, atol=1e-6)


@needs_mps
class TestSearchsortedSwitch:
    def test_uses_native_searchsorted(self, monkeypatch):
        from pystatistics.mice.backends import _gpu_methods

        sorted_obs = torch.sort(torch.randn(4, 100)).values.to("mps")
        yhat_mis = torch.randn(4, 30).to("mps")
        expected = torch.searchsorted(sorted_obs.cpu(), yhat_mis.cpu())

        monkeypatch.setenv(ENV_VAR, "searchsorted")
        got = _gpu_methods._insertion_rank(sorted_obs, yhat_mis).cpu()
        assert torch.equal(got, expected)

    def test_same_ranks_on_tied_data(self, monkeypatch):
        from pystatistics.mice.backends import _gpu_methods

        # ``+ 0.0`` turns -0.0 into 0.0, which older MPS sorts keep apart.
        sorted_obs = torch.sort(torch.randn(4, 100).round() + 0.0).values.to("mps")
        yhat_mis = (torch.randn(4, 30).round() + 0.0).to("mps")
        monkeypatch.delenv(ENV_VAR, raising=False)
        default = _gpu_methods._insertion_rank(sorted_obs, yhat_mis)
        monkeypatch.setenv(ENV_VAR, "searchsorted")
        naive = _gpu_methods._insertion_rank(sorted_obs, yhat_mis)
        assert torch.equal(default, naive)


@needs_mps
class TestEndToEnd:
    @pytest.fixture(scope="class")
    def miss(self):
        from pystatistics.mice import datasets

        complete = datasets.make_gaussian_complete(300, seed=1)
        return datasets.make_mcar(complete, 0.25, seed=2)

    @pytest.mark.parametrize("switch", ["tri_solve", "sync", "searchsorted", "all"])
    def test_runs_and_is_finite(self, monkeypatch, miss, switch):
        from pystatistics.mice import mice

        monkeypatch.setenv(ENV_VAR, switch)
        sol = mice(miss, n_imputations=4, max_iter=5, method="pmm", seed=3, backend="gpu")
        for d in sol.completed_datasets():
            assert np.isfinite(np.asarray(d, dtype=float)).all()

    def test_sync_gives_identical_imputations(self, monkeypatch, miss):
        from pystatistics.mice import mice

        monkeypatch.delenv(ENV_VAR, raising=False)
        a = mice(miss, n_imputations=4, max_iter=5, method="norm", seed=5, backend="gpu")
        monkeypatch.setenv(ENV_VAR, "sync")
        b = mice(miss, n_imputations=4, max_iter=5, method="norm", seed=5, backend="gpu")
        for x, y in zip(a.completed_datasets(), b.completed_datasets()):
            np.testing.assert_array_equal(np.asarray(x, float), np.asarray(y, float))

    def test_bad_value_fails_loud(self, monkeypatch, miss):
        from pystatistics.mice import mice

        monkeypatch.setenv(ENV_VAR, "everything")
        with pytest.raises(ValueError, match=ENV_VAR):
            mice(miss, n_imputations=2, max_iter=2, seed=0, backend="gpu")
