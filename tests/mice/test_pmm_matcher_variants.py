"""The PMM donor matcher's device- and version-specific variants agree exactly.

Which variant runs depends on the device and the torch version. They may differ
in speed only: for the same generator state every one must pick the same donors,
so upgrading torch does not change seeded imputations.
"""

import numpy as np
import pytest

from pystatistics.mice.methods import pmm

torch = pytest.importorskip("torch")

from pystatistics.mice.backends import _gpu_methods as gm  # noqa: E402

needs_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)

SHAPES = [(1, 4), (3, 7), (6, 20), (11, 50), (500, 300), (4000, 1000)]


def _data(kind, n_obs, n_mis, seed):
    """Observed and missing predictions, four chains."""
    r = np.random.default_rng(seed)
    obs, mis = r.normal(size=(4, n_obs)), r.normal(size=(4, n_mis))
    if kind == "rounded":
        obs, mis = obs.round(1), mis.round(1)
    elif kind == "integer":       # half-integer queries are equidistant
        obs, mis = (2 * obs).round(), (2 * mis).round() / 2
    elif kind == "binary":        # includes -0.0 against 0.0
        obs, mis = np.where(obs > 0, 1.0, -0.0), (mis > 0) / 2
    elif kind == "constant":
        obs, mis = np.full_like(obs, 1.5), mis.round()
    return obs, mis


KINDS = ["continuous", "rounded", "integer", "binary", "constant"]


def _use_variant(monkeypatch, native, cummax):
    monkeypatch.setattr(gm, "mps_native_kernels", lambda: native)
    monkeypatch.setattr(gm, "_mps_has_cummax", lambda: cummax)


@needs_mps
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", SHAPES)
def test_mps_variants_pick_identical_donors(monkeypatch, kind, shape):
    variants = [(False, False)]
    if gm._mps_has_cummax():
        variants.append((False, True))
    if gm.mps_native_kernels():
        variants.append((True, True))
    for seed in range(3):
        obs, mis = (
            torch.tensor(a, dtype=torch.float32, device="mps")
            for a in _data(kind, *shape, seed)
        )
        picks = []
        for native, cummax in variants:
            _use_variant(monkeypatch, native, cummax)
            gen = torch.Generator(device="mps").manual_seed(seed)
            picks.append(gm._match_donors_windowed(mis, obs, 5, gen).cpu())
            monkeypatch.undo()
        for other in picks[1:]:
            assert torch.equal(picks[0], other)


@needs_mps
def test_nan_query_leaves_other_rows_unchanged():
    obs = torch.randn(2, 50, device="mps")
    mis = torch.randn(2, 20, device="mps")
    bad = mis.clone()
    bad[0, 3] = float("nan")

    def run(q):
        gen = torch.Generator(device="mps").manual_seed(0)
        return gm._match_donors_windowed(q, obs, 5, gen).cpu()

    clean, dirty = run(mis), run(bad)
    assert ((dirty >= 0) & (dirty < 50)).all()
    keep = torch.ones_like(clean, dtype=torch.bool)
    keep[0, 3] = False
    assert torch.equal(clean[keep], dirty[keep])


@needs_mps
def test_nan_observed_gives_in_range_indices():
    obs = torch.randn(2, 50, device="mps")
    obs[1, :30] = float("nan")
    gen = torch.Generator(device="mps").manual_seed(0)
    idx = gm._match_donors_windowed(torch.randn(2, 20, device="mps"), obs, 5, gen)
    assert ((idx >= 0) & (idx < 50)).all()


@pytest.mark.parametrize("kind", KINDS)
def test_tie_spans_match_brute_force(kind):
    obs, _ = _data(kind, 300, 1, 0)
    so = torch.sort(torch.tensor(obs)).values
    first, end = gm._tie_bounds_by_scan(so)
    run, bounds = gm._tie_runs(so)
    same = so.unsqueeze(2) == so.unsqueeze(1)
    lo, count = same.long().argmax(dim=2), same.sum(dim=2)
    assert torch.equal(first.long(), lo)
    assert torch.equal(end.long(), lo + count)
    assert torch.equal(bounds.gather(1, run), lo)
    assert torch.equal(bounds.gather(1, run + 1), lo + count)


def test_cpu_result_independent_of_shortcut():
    # A repeated value far from every query turns the no-ties shortcut off
    # without changing any donor.
    r = np.random.default_rng(0)
    obs, mis = r.normal(size=400), r.normal(size=100)
    base = pmm._match_donors(mis, obs, 5, np.random.default_rng(1))
    padded = np.r_[obs, 1e6, 1e6]
    full = pmm._match_donors(mis, padded, 5, np.random.default_rng(1))
    np.testing.assert_array_equal(base, full)
