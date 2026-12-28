"""
Batched GPU imputation methods: ``norm`` and ``pmm``.

These mirror ``methods/norm.py`` and ``methods/pmm.py`` but operate on tensors
batched over the ``m`` chains. Each takes the observed/missing predictor blocks
for one target column across all chains and returns the imputed values for every
chain at once, so a whole sweep step is a handful of batched kernels.

The GPU backend dispatches to these by method name; a name with no GPU
implementation is refused by the backend (fail loud, Rule 1) rather than
silently downgraded.
"""

from __future__ import annotations

from pystatistics.mice.backends._gpu_linreg import (
    add_intercept,
    batched_bayes_linreg_draw,
)
from pystatistics.mice.backends._gpu_logreg import gpu_logreg_impute
from pystatistics.mice.backends._gpu_polyreg import gpu_polyreg_impute
from pystatistics.mice.backends._gpu_polr import gpu_polr_impute
from pystatistics.mice.backends._naive import is_naive


def gpu_norm_impute(y_obs, X_obs, X_mis, gen, *, donors=None):
    """Batched Bayesian linear-regression imputation (R ``norm``).

    Parameters mirror the CPU method but are batched: ``y_obs`` (m, n_obs),
    ``X_obs`` (m, n_obs, q), ``X_mis`` (m, n_mis, q). Returns (m, n_mis).
    ``donors`` is accepted and ignored so the backend can call every method
    with one uniform signature.
    """
    import torch

    draw = batched_bayes_linreg_draw(y_obs, X_obs, gen)
    Xa_mis = add_intercept(X_mis)
    yhat_mis = (Xa_mis @ draw.beta_draw.unsqueeze(-1)).squeeze(-1)  # (m, n_mis)
    noise = torch.randn(
        yhat_mis.shape, generator=gen, dtype=yhat_mis.dtype, device=yhat_mis.device
    )
    return yhat_mis + draw.sigma_draw[:, None] * noise


def gpu_pmm_impute(y_obs, X_obs, X_mis, gen, *, donors=5):
    """Batched predictive mean matching (R ``pmm``, matchtype=1).

    Observed fitted values use ``beta_hat``; missing fitted values use the
    posterior draw ``beta*``. For each missing row in each chain, pick one of
    the ``k`` nearest observed fitted values at random and copy that observed
    value. Returns (m, n_mis).

    Fail loud (Rule 1): a row whose predicted mean is non-finite — a failed
    Gram factor upstream, or a NaN predictor — yields ``NaN``, never a donor
    copy. Because donors are copies of OBSERVED values, a NaN-blind match
    stays finite no matter how degenerate the fit (the sort/argmin under NaN
    picks an arbitrary donor), so unlike ``norm`` the corruption is invisible
    to the backend's end-of-sweep non-finite guard — a silently scrambled
    chain-step. A non-finite ``yhat_obs`` anywhere in a chain invalidates that
    chain's whole sorted donor ordering, so it masks the entire chain, while a
    non-finite ``yhat_mis`` masks just that row. Finite rows are unaffected
    (same donors, same RNG consumption) — the ``_sample_categories`` pattern.
    """
    import torch

    draw = batched_bayes_linreg_draw(y_obs, X_obs, gen)
    Xa_obs = add_intercept(X_obs)
    Xa_mis = add_intercept(X_mis)
    yhat_obs = (Xa_obs @ draw.beta_hat.unsqueeze(-1)).squeeze(-1)   # (m, n_obs)
    yhat_mis = (Xa_mis @ draw.beta_draw.unsqueeze(-1)).squeeze(-1)  # (m, n_mis)

    donor_idx = _match_donors_windowed(yhat_mis, yhat_obs, donors, gen)
    # Copy the observed donor values (gather along the observed-row axis).
    out = torch.gather(y_obs, 1, donor_idx)                    # (m, n_mis)
    finite_row = torch.isfinite(yhat_mis) & torch.isfinite(yhat_obs).all(
        dim=1, keepdim=True
    )
    return torch.where(finite_row, out, torch.full_like(out, float("nan")))


def _match_donors_windowed(yhat_mis, yhat_obs, donors, gen):
    """Batched sorted-window k-NN donor search — the GPU port of the CPU matcher.

    Sorts each chain's observed predictions once, then for every missing value
    searches a width-``2k`` window around its insertion point instead of forming
    the dense ``(m, n_mis, n_obs)`` distance tensor. Memory drops from
    ``O(m·n_mis·n_obs)`` to ``O(m·n_mis·k)``; the window holds the ``k``
    smallest *distances* exactly (``k`` nearest lie in ``[pos-k, pos+k-1]`` of
    the sorted array). A run of tied donors can extend past it, so the window
    only selects a distance — that of a uniformly chosen one of the ``k``
    nearest — and the donor is drawn uniformly from all donors at that distance.
    Ties are thus broken at random per missing value, whatever the row order.
    Returns the chosen *original* observed-row index per (chain, missing row).

    Non-finite predictions give arbitrary but in-range indices; the caller
    masks those rows.

    Within the window the candidate values are a contiguous slice of the sorted
    array, so the distances to the query are unimodal (V-shaped) and the k
    nearest are a *contiguous block*. We find its start elementwise plus a tiny
    argmax instead of with ``topk``, which is slow on both MPS and CUDA. Shared
    by both devices.
    """
    import torch

    m, n_obs = yhat_obs.shape
    n_mis = yhat_mis.shape[1]
    device = yhat_obs.device
    k = min(donors, n_obs)
    w = min(2 * k, n_obs)

    # Sort donor predictions per chain; ``order`` maps back to original rows.
    sorted_obs, order = torch.sort(yhat_obs, dim=1)               # (m, n_obs)
    pos = _insertion_rank(sorted_obs, yhat_mis)                  # (m, n_mis)
    start = torch.clamp(pos - k, min=0, max=n_obs - w)           # (m, n_mis)
    win = start.unsqueeze(-1) + torch.arange(w, device=device)   # (m, n_mis, w)

    # Gather only the window's (sorted) values — no dense materialisation.
    b = torch.arange(m, device=device)[:, None, None]
    cand_vals = sorted_obs[b, win]                               # (m, n_mis, w)
    dist = (cand_vals - yhat_mis.unsqueeze(-1)).abs()           # V-shaped in w

    # Slide the k-block right while the entry it drops is no closer than the one
    # it gains; stop at the first start where that fails. (Comparing the blocks'
    # farthest entries instead would confuse blocks tied on that entry, and could
    # leave out closer donors.)
    stop = torch.ones((m, n_mis, w - k + 1), dtype=torch.long, device=device)
    stop[..., :-1] = (dist[..., : w - k] < dist[..., k:]).long()
    s = stop.argmax(dim=-1)                                     # (m, n_mis), first

    # Pick one of the k nearest per (chain, missing row); keep its distance.
    pick = torch.randint(0, k, (m, n_mis), generator=gen, device=device)
    chosen = start + s + pick                                   # (m, n_mis)
    chosen_dist = (sorted_obs.gather(1, chosen) - yhat_mis).abs()

    # Donors at that distance: the run of equal values around ``chosen``, plus
    # possibly one run equally far away on the other side of the query. The
    # strictly closer donors (all in the window) lie contiguously between them.
    run, bounds = _tie_runs(sorted_obs)
    run_c = run.gather(1, chosen)
    lo, hi = bounds.gather(1, run_c), bounds.gather(1, run_c + 1)
    n_closer = (dist < chosen_dist.unsqueeze(-1)).sum(dim=-1)
    is_below = sorted_obs.gather(1, chosen) <= yhat_mis
    other = torch.where(is_below, hi + n_closer, lo - n_closer - 1)
    clamped = other.clamp(0, n_obs - 1)
    two_sided = (other == clamped) & (
        (sorted_obs.gather(1, clamped) - yhat_mis).abs() == chosen_dist
    )
    run_o = run.gather(1, clamped)
    lo2, hi2 = bounds.gather(1, run_o), bounds.gather(1, run_o + 1)
    n_own = hi - lo
    n_tied = n_own + (hi2 - lo2) * two_sided

    # Uniform draw over the tied donors, as an integer remainder: float32
    # uniforms are too coarse for long runs. Bias is at most n_obs / 2**31.
    u = torch.randint(0, 2**31 - 1, (m, n_mis), generator=gen, device=device)
    offset = u % n_tied
    final = torch.where(offset < n_own, lo + offset, lo2 + offset - n_own)
    return torch.gather(order, 1, final)                        # original obs idx


def _tie_runs(sorted_obs):
    """Runs of equal values in each row of ``sorted_obs`` (m, n).

    Returns ``(run, bounds)``: ``run`` (m, n) numbers the run each position is
    in, and run ``r`` spans positions ``bounds[r]`` to ``bounds[r + 1] - 1``.
    """
    import torch

    m, n = sorted_obs.shape
    device = sorted_obs.device
    is_start = torch.ones((m, n), dtype=torch.bool, device=device)
    is_start[:, 1:] = sorted_obs[:, 1:] != sorted_obs[:, :-1]
    run = torch.cumsum(is_start, dim=1, dtype=torch.int32).long() - 1
    # Positions that start no run write to a throwaway final column; ``n`` fills
    # the rest, so it also ends the last run.
    bounds = torch.full((m, n + 2), n, dtype=torch.long, device=device)
    idx = torch.arange(n, device=device).expand(m, n)
    bounds.scatter_(1, torch.where(is_start, run, n + 1), idx)
    return run, bounds


def _insertion_rank(sorted_obs, yhat_mis):
    """Insertion rank of each missing prediction among the sorted observed
    predictions: ``pos[i] = #{observed < yhat_mis[i]}``.

    Device bridge — the one op that genuinely splits by device. ``searchsorted``
    is fast on CUDA; on MPS it was pathologically slow (~1136x CUDA at n=20k)
    under the MPSGraph-routed kernels of torch <= 2.12, so this path
    reconstructs the same ranks from one combined stable sort + ``cumsum`` +
    scatter-back (all MPS-fast primitives).

    A retirement of this bridge in favor of PyTorch 2.13's fast native-Metal
    ``searchsorted`` was attempted and REVERTED on 2026-08-12. The "±1 tie
    convention" the two paths share holds only for near-unique values: on
    heavily tied columns (real survey data) the bridge behaves like
    ``side='right'`` while native ``searchsorted`` defaults to ``side='left'``,
    so the donor-window *seed* shifts by whole tie-block widths. The k smallest
    distances, and so the distribution of the donor drawn, are the same either
    way, but the individual draws can differ. At the time, when the window also
    limited which tied donors could be drawn, the difference changed the
    chained-equations trajectory, and on the float32-only MPS path that
    trajectory pushed real-survey mixed-type fits (CSES and GSS at n=10k,
    m=20, maxit=10) into non-finite refusals that the bridge's trajectory
    completes (verified: 6.0.1 and 6.1.0+bridge complete in ~45 s; 6.1.0 with
    native searchsorted is refused by the end-of-sweep guard). CUDA has always
    used native searchsorted and survives the same trajectory because its
    discrete-GLM fits run in float64. Do not retire the bridge again without a
    robustness fix that lets fp32 categorical fits survive either trajectory.
    """
    import torch

    if sorted_obs.device.type != "mps" or is_naive("searchsorted"):
        return torch.searchsorted(sorted_obs, yhat_mis)

    m, n_obs = sorted_obs.shape
    n_mis = yhat_mis.shape[1]
    device = sorted_obs.device
    allv = torch.cat([sorted_obs, yhat_mis], dim=1)             # (m, n_obs+n_mis)
    is_mis = torch.cat(
        [
            torch.zeros((m, n_obs), device=device, dtype=torch.long),
            torch.ones((m, n_mis), device=device, dtype=torch.long),
        ],
        dim=1,
    )
    sort_order = torch.argsort(allv, dim=1, stable=True)
    sorted_is_mis = torch.gather(is_mis, 1, sort_order)
    obs_before = torch.cumsum(1 - sorted_is_mis, dim=1) - (1 - sorted_is_mis)
    orig_mis = (sort_order - n_obs).clamp_min(0)
    # Route non-missing slots to a throwaway column so only missing slots write.
    tgt = torch.where(
        sorted_is_mis.bool(), orig_mis, torch.full_like(orig_mis, n_mis)
    )
    pos_ext = torch.zeros((m, n_mis + 1), device=device, dtype=obs_before.dtype)
    pos_ext.scatter_(1, tgt, obs_before)
    return pos_ext[:, :n_mis]


# Method-name -> batched implementation. The backend translates the design's
# per-column method name through this table; unknown names are refused there.
GPU_METHODS = {
    "norm": gpu_norm_impute,
    "pmm": gpu_pmm_impute,
    "logreg": gpu_logreg_impute,
    "polyreg": gpu_polyreg_impute,
    "polr": gpu_polr_impute,
}
