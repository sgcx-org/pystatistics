"""
Host-FP64 recompute of FP32 logreg Gram factors that fail on the first try.

The penalised logistic Gram ``X'WX + R`` is PD in exact arithmetic, so a
first-try FP32 failure means the device copy is wrong: FP32 accumulation, or
the MPS allocator-state matmul misread (measured on an M2 Max under torch
2.14.1 in the polyreg Hessian, lambda_min -61 vs the true +0.22; see
``test_gpu_polyreg_refactor.py``). Before this fix ``_pd_gram_cholesky``
escalated Levenberg-Marquardt damping until the WRONG matrix factored. The
result was finite, so the corruption stayed silent: a distorted IRLS step and a
far-too-narrow posterior. ``_gpu_logreg._factor_gram`` now refactors those
chains from a host-FP64 recompute.

The misread cannot be triggered on demand, so an error of the measured shape is
injected into the FP32 Gram of the LAST chain (inputs stay intact). Runs on CPU
FP32 (the fix is gated on dtype, not device) and on MPS when available.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pystatistics.mice.backends import _gpu_logreg as lg
from pystatistics.mice.backends._gpu_linreg import add_intercept
from pystatistics.mice.backends._gpu_polr import _pd_cholesky


def _devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    if bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def _inputs(device, dtype=torch.float32, m=4, n=600, q=4, seed=0):
    """A well-identified binary problem, batched over ``m`` chains."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((m, n, q))
    eta = X @ (rng.standard_normal(q) * 0.8)
    y = (rng.random((m, n)) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
    t = lambda a: torch.as_tensor(a, device=device, dtype=dtype)  # noqa: E731
    return t(y), t(X)


def _irls_start(y, X):
    """(Xa, w, ridge_diag) at the IRLS start, as batched_logistic_irls builds them."""
    Xa = add_intercept(X)
    ridge_diag, beta0 = lg._penalty_terms(y, Xa)
    p = torch.sigmoid((Xa @ beta0.unsqueeze(-1)).squeeze(-1))
    w = (p * (1.0 - p)).clamp_min(lg._W_FLOOR)
    return Xa, w, ridge_diag


def _misread_last_chain(monkeypatch, *, calls=None):
    """Corrupt the LAST chain of every FP32 Gram with an indefinite error; FP64
    (host) Grams are computed correctly. Returns the uncorrupted function."""
    orig = lg._ridged_gram

    def corrupted(Xa, w, ridge_diag):
        G = orig(Xa, w, ridge_diag)
        if calls is not None:
            calls.append(G.dtype)
        if G.dtype != torch.float32:
            return G
        G = G.clone()
        G[-1, 1, 1] = G[-1, 1, 1] - 1.5 * torch.diagonal(G[-1]).mean()
        return G

    monkeypatch.setattr(lg, "_ridged_gram", corrupted)
    return orig


def _host_truth(orig, Xa, w, ridge_diag, c):
    c = c % Xa.shape[0]
    G64 = orig(Xa[c:c + 1].cpu().double(), w[c:c + 1].cpu().double(),
               ridge_diag[c:c + 1].cpu().double())
    return lg._pd_gram_cholesky(G64)[0].to(torch.float32)


@pytest.mark.parametrize("device", _devices())
class TestFactorGram:
    def test_corrupted_chain_gets_host_fp64_factor(self, device, monkeypatch):
        y, X = _inputs(device)
        Xa, w, ridge_diag = _irls_start(y, X)
        orig = _misread_last_chain(monkeypatch)
        truth = _host_truth(orig, Xa, w, ridge_diag, -1)

        # Pre-fix behaviour: LM damping factors the WRONG matrix. The result is
        # finite (invisible to every guard) but far from the true factor.
        damped = lg._pd_gram_cholesky(lg._ridged_gram(Xa, w, ridge_diag))
        assert torch.isfinite(damped[-1]).all()
        assert (damped[-1].cpu() - truth).abs().max() > 1.0

        L = lg._factor_gram(Xa, w, ridge_diag)
        assert torch.equal(L[-1].cpu(), truth)
        # Healthy chains: bit-identical to the plain device factor.
        assert torch.equal(L[:-1].cpu(), damped[:-1].cpu())

    def test_healthy_problem_is_untouched(self, device, monkeypatch):
        y, X = _inputs(device)
        Xa, w, ridge_diag = _irls_start(y, X)
        calls = []
        orig = lg._ridged_gram

        def counting(*a):
            calls.append(a[0].dtype)
            return orig(*a)

        monkeypatch.setattr(lg, "_ridged_gram", counting)
        L = lg._factor_gram(Xa, w, ridge_diag)
        expected = lg._pd_gram_cholesky(orig(Xa, w, ridge_diag))
        assert torch.equal(L.cpu(), expected.cpu())
        assert calls == [torch.float32]  # no host recompute

    def test_nan_input_stays_non_finite(self, device):
        y, X = _inputs(device)
        X = X.clone()
        X[-1, 0, 0] = float("nan")
        Xa, w, ridge_diag = _irls_start(y, X)
        L = lg._factor_gram(Xa, w, ridge_diag)
        assert not torch.isfinite(L[-1]).all()
        assert torch.isfinite(L[:-1]).all()

    def test_irls_posterior_factor_matches_uncorrupted_fit(self, device, monkeypatch):
        """End to end through the IRLS loop: the corrupted chain's returned
        posterior factor matches an uncorrupted fit's (FP32 tolerance). Before
        the fix it was the heavily damped factor of the wrong Gram."""
        y, X = _inputs(device)
        Xa = add_intercept(X)
        beta_ref, L_ref = lg.batched_logistic_irls(y, Xa)
        _misread_last_chain(monkeypatch)
        beta, L = lg.batched_logistic_irls(y, Xa)
        assert torch.isfinite(L).all()
        torch.testing.assert_close(beta[-1].cpu(), beta_ref[-1].cpu(), rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(L[-1].cpu(), L_ref[-1].cpu(), rtol=1e-3, atol=1e-3)


def test_fp64_grams_are_not_rechecked(monkeypatch):
    """CUDA/CPU run the discrete fits in FP64: no extra host sync or recompute."""
    y, X = _inputs("cpu", dtype=torch.float64)
    Xa, w, ridge_diag = _irls_start(y, X)
    calls = []
    _misread_last_chain(monkeypatch, calls=calls)
    lg._factor_gram(Xa, w, ridge_diag)
    assert calls == [torch.float64]


def test_pd_cholesky_escalation_mask():
    """``return_escalated`` reports exactly the chains not factored on the first
    try, and never changes the factor."""
    eye = torch.eye(3, dtype=torch.float64)
    H = torch.stack([eye * 2.0, torch.diag(torch.tensor([1.0, -5.0, 1.0], dtype=torch.float64))])
    base = torch.zeros(2, dtype=torch.float64)
    L_plain = _pd_cholesky(H, base, eye)
    L, escalated = _pd_cholesky(H, base, eye, return_escalated=True)
    assert torch.equal(L, L_plain)
    assert escalated.tolist() == [False, True]
