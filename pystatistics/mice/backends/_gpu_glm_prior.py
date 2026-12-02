"""
Batched (per-chain) mirror of ``methods/_glm_prior.py`` for the GPU
discrete-outcome models: the weakly-informative Normal(0, 2.5^2) slope prior on
Gelman et al. (2008) units. See that module for the definition, properties and
the stated deviations from Gelman et al.'s default.
"""

from __future__ import annotations

from pystatistics.mice.methods._glm_prior import PRIOR_SCALE


def slope_units_t(X):
    """Per-chain Gelman unit ``s_c`` (m, q) of ``X`` (m, n, q): range for
    two-valued columns, 2 * sample sd otherwise, 1 for constant columns."""
    import torch

    m, n, q = X.shape
    if q == 0:
        return torch.ones((m, 0), dtype=X.dtype, device=X.device)
    if n == 0:
        return torch.ones((m, q), dtype=X.dtype, device=X.device)
    lo = X.amin(dim=1)                                              # (m, q)
    hi = X.amax(dim=1)                                              # (m, q)
    rng_c = hi - lo
    at_ends = (X == lo[:, None, :]) | (X == hi[:, None, :])
    two_valued = at_ends.all(dim=1) & (rng_c > 0)
    if n > 1:
        sd = X.std(dim=1, unbiased=True)
    else:
        sd = torch.zeros_like(lo)
    units = torch.where(two_valued, rng_c, 2.0 * sd)
    return torch.where(units > 0, units, torch.ones_like(units))


def slope_prior_precision_t(X, tau: float = PRIOR_SCALE):
    """Per-chain prior precision ``(s_c / tau)^2`` (m, q) for the slope columns
    of ``X`` (m, n, q), no intercept column."""
    if not tau > 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    return (slope_units_t(X) / tau) ** 2
