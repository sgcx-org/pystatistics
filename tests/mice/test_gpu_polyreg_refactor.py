"""
Host-FP64 recompute of failed FP32 polyreg Hessian factors.

On an M2 Max under torch 2.14.1, the MPS allocator-state matmul misread
(docs/GPU_NOTES.md) handed the polyreg Newton a Hessian for the LAST chain that
was wrong by a block-tiled error of several percent of scale (lambda_min -61 vs
the true +0.22). The device factor failed at every Newton iteration, the chain
froze, its posterior factor was NaN, and the end-of-sweep guard refused the
whole BRFSS n=50k run. ``_gpu_polyreg._factor_hessian`` now recomputes exactly
the failed chains' Hessians on the host in FP64.

The misread itself cannot be triggered on demand, so these tests inject an
error of the measured shape into the FP32 Hessian (only the FP32 call is
corrupted; the inputs stay intact, as measured). They run on CPU FP32 (the fix is
gated on the factor's dtype, not on the device) and on MPS when available.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pystatistics.mice.backends import _gpu_polyreg as pr
from pystatistics.mice.backends._gpu_linreg import _cholesky_ridged, add_intercept


def _devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    if bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def _inputs(device, dtype=torch.float32, m=4, n=600, q=4, K=4, seed=0):
    """A well-identified multinomial problem, batched over ``m`` chains."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((m, n, q))
    B = rng.standard_normal((q, K)) * 0.8
    logits = X @ B
    p = np.exp(logits - logits.max(axis=2, keepdims=True))
    p /= p.sum(axis=2, keepdims=True)
    u = rng.random((m, n, 1))
    y = (p.cumsum(axis=2) < u).sum(axis=2).clip(0, K - 1)
    y[:, :K] = np.arange(K)  # every class observed in every chain
    t = lambda a: torch.as_tensor(a, device=device, dtype=dtype)  # noqa: E731
    return t(y), t(X), K


def _newton_start(y, X, K):
    """(Xa, pnr, pen) at the Newton start, as batched_multinomial_newton builds them."""
    Xa = add_intercept(X)
    m, n, P = Xa.shape
    knr = K - 1
    y1 = torch.zeros((m, n, K), dtype=Xa.dtype, device=Xa.device)
    y1.scatter_(2, y.to(torch.int64).unsqueeze(-1), 1.0)
    counts = y1.sum(dim=1)
    beta = torch.zeros((m, knr, P), dtype=Xa.dtype, device=Xa.device)
    beta[:, :, 0] = torch.log(counts[:, :knr] / counts[:, knr:])
    pnr = pr._log_probs(Xa @ beta.transpose(1, 2)).exp()[:, :, :knr]
    return Xa, pnr, pr._penalty_diag(Xa, knr)


def _misread_last_chain(monkeypatch, *, calls=None):
    """Corrupt the LAST chain of every FP32 Hessian with a block-tiled,
    indefinite error far beyond the 1e-2*scale jitter ceiling (the measured
    signature); FP64 (host) Hessians are computed correctly."""
    orig = pr._multinomial_hessian

    def corrupted(Xa, pnr, pen):
        H = orig(Xa, pnr, pen)
        if calls is not None:
            calls.append(H.dtype)
        if H.dtype != torch.float32:
            return H
        P = Xa.shape[2]
        knr = pnr.shape[2]
        scale = torch.diagonal(H[-1]).mean()
        e = torch.zeros((P, P), dtype=H.dtype, device=H.device)
        e[1, 1] = -0.5 * scale  # tiled into every class block -> lambda_min << 0
        tile = torch.kron(torch.ones((knr, knr), dtype=H.dtype, device=H.device), e)
        H = H.clone()
        H[-1] = H[-1] + tile
        return H

    monkeypatch.setattr(pr, "_multinomial_hessian", corrupted)
    return orig


@pytest.mark.parametrize("device", _devices())
class TestFactorHessian:
    def test_corrupted_chain_gets_host_fp64_factor(self, device, monkeypatch):
        y, X, K = _inputs(device)
        Xa, pnr, pen = _newton_start(y, X, K)
        orig = _misread_last_chain(monkeypatch)

        # Without the recompute the corrupted chain's factor is the NaN poison.
        plain = _cholesky_ridged(pr._multinomial_hessian(Xa, pnr, pen))
        assert not torch.isfinite(plain[-1]).all()

        L = pr._factor_hessian(Xa, pnr, pen)
        assert torch.isfinite(L).all()
        # The repaired chain is the FP64 factor of the TRUE Hessian.
        H64 = orig(Xa[-1:].cpu().double(), pnr[-1:].cpu().double(), pen[-1:].cpu().double())
        L64 = _cholesky_ridged(H64)[0].to(torch.float32)
        assert torch.equal(L[-1].cpu(), L64)
        # Healthy chains are bit-identical to the plain device factor.
        assert torch.equal(L[:-1].cpu(), plain[:-1].cpu())

    def test_healthy_problem_is_untouched(self, device, monkeypatch):
        y, X, K = _inputs(device)
        Xa, pnr, pen = _newton_start(y, X, K)
        calls = []
        orig = pr._multinomial_hessian

        def counting(*a):
            calls.append(a[0].dtype)
            return orig(*a)

        monkeypatch.setattr(pr, "_multinomial_hessian", counting)
        L = pr._factor_hessian(Xa, pnr, pen)
        expected = _cholesky_ridged(orig(Xa, pnr, pen))
        assert torch.equal(L.cpu(), expected.cpu())
        assert calls == [torch.float32]  # no host recompute

    def test_genuinely_degenerate_chain_stays_nan(self, device):
        # A NaN predictor is degenerate in any precision: the host recompute
        # must not mask it (the end-of-sweep guard has to see it).
        y, X, K = _inputs(device)
        X = X.clone()
        X[-1, 0, 0] = float("nan")
        Xa, pnr, pen = _newton_start(y, X, K)
        L = pr._factor_hessian(Xa, pnr, pen)
        assert not torch.isfinite(L[-1]).all()
        assert torch.isfinite(L[:-1]).all()


def test_fp64_factors_are_not_rechecked(monkeypatch):
    """CUDA/CPU run the discrete fits in FP64: no extra host sync or recompute."""
    y, X, K = _inputs("cpu", dtype=torch.float64)
    Xa, pnr, pen = _newton_start(y, X, K)
    calls = []
    _misread_last_chain(monkeypatch, calls=calls)
    pr._factor_hessian(Xa, pnr, pen)
    assert calls == [torch.float64]


@pytest.mark.parametrize("device", _devices())
def test_polyreg_impute_completes_under_misread(device, monkeypatch):
    """End to end: the measured failure (a misread on the last chain at every
    Newton iteration) used to give that chain all-NaN imputations; with the
    recompute every chain imputes valid categories."""
    y, X, K = _inputs(device, m=3, n=800)
    X_mis = X[:, :50, :].clone()
    # Force the FP32 working precision on CPU too (MPS already uses it).
    monkeypatch.setattr(pr, "discrete_glm_compute_dtype", lambda dev, dt: dt)
    _misread_last_chain(monkeypatch)
    gen = torch.Generator(device=device)
    gen.manual_seed(7)
    out = pr.gpu_polyreg_impute(y, X, X_mis, gen, n_classes=K).cpu().numpy()
    assert np.isfinite(out).all()
    assert set(np.unique(out)).issubset(set(range(K)))
