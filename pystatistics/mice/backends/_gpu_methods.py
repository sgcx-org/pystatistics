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

from pystatistics.core.compute.device import mps_native_kernels
from pystatistics.mice.backends._gpu_linreg import (
    add_intercept,
    batched_bayes_linreg_draw,
)
from pystatistics.mice.backends._gpu_logreg import gpu_logreg_impute
from pystatistics.mice.backends._gpu_polr import gpu_polr_impute
from pystatistics.mice.backends._gpu_polyreg import gpu_polyreg_impute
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

    s = _nearest_block_start(cand_vals, yhat_mis, dist, k)      # (m, n_mis)

    # Pick one of the k nearest per (chain, missing row); keep its distance.
    pick = torch.randint(0, k, (m, n_mis), generator=gen, device=device)
    chosen = start + s + pick                                   # (m, n_mis)
    chosen_val = sorted_obs.gather(1, chosen)
    chosen_dist = (chosen_val - yhat_mis).abs()

    # Donors at that distance: the run of equal values around ``chosen``, plus
    # possibly one run equally far away on the other side of the query. The
    # strictly closer donors (all in the window) lie contiguously between them.
    tie_span = _tie_span_lookup(sorted_obs)
    lo, hi = tie_span(chosen, chosen_val)
    n_closer = (dist < chosen_dist.unsqueeze(-1)).sum(dim=-1)
    is_below = chosen_val <= yhat_mis
    other = torch.where(is_below, hi + n_closer, lo - n_closer - 1)
    clamped = other.clamp(0, n_obs - 1)
    other_val = sorted_obs.gather(1, clamped)
    two_sided = (other == clamped) & ((other_val - yhat_mis).abs() == chosen_dist)
    lo2, hi2 = tie_span(clamped, other_val)
    n_own = hi - lo
    # The two clamps below act only on rows with non-finite predictions, whose
    # spans can be empty: they rule out a zero divisor and a bad index.
    n_tied = (n_own + (hi2 - lo2) * two_sided).clamp(min=1)

    # Uniform draw over the tied donors, as an integer remainder: float32
    # uniforms are too coarse for long runs. Bias is at most n_obs / 2**31.
    u = torch.randint(0, 2**31 - 1, (m, n_mis), generator=gen, device=device)
    offset = u % n_tied
    final = torch.where(offset < n_own, lo + offset, lo2 + offset - n_own)
    return torch.gather(order, 1, final.clamp(0, n_obs - 1))    # original obs idx


def _nearest_block_start(cand_vals, yhat_mis, dist, k):
    """Offset, within each window, of the block of the ``k`` nearest candidates.

    Slides the k-block right while the entry it drops is no closer than the one
    it gains; stops at the first start where that fails. (Comparing the blocks'
    farthest entries instead would confuse blocks tied on that entry, and could
    leave out closer donors.) Returns (m, n_mis).

    ``cand_vals`` and ``dist`` are (m, n_mis, w), ascending in value along ``w``.
    Both branches give the same donor for the same draw.
    """
    import torch

    dropped, gained = dist[..., :-k], dist[..., k:]              # empty if w == k
    if dist.device.type == "mps":
        # ``argmax`` is slow in older MPS builds, so count the slides instead.
        # That needs a condition that never turns true again once false: always
        # slide while the gained entry is at or below the query, never once the
        # dropped entry is at or above it, and compare distances in between.
        # It can differ from the other branch only by sliding over equal values.
        q = yhat_mis.unsqueeze(-1)
        slide = (cand_vals[..., k:] <= q) | (
            (cand_vals[..., :-k] < q) & (dropped >= gained)
        )
        return slide.sum(dim=-1)
    m, n_mis, w = dist.shape
    stop = torch.ones((m, n_mis, w - k + 1), dtype=torch.long, device=dist.device)
    stop[..., :-1] = (dropped < gained).long()
    return stop.argmax(dim=-1)


def _tie_span_lookup(sorted_obs):
    """Return ``span(idx, values) -> (lo, hi)`` for the rows of ``sorted_obs``.

    ``values`` are the entries of ``sorted_obs`` at positions ``idx``; the entries
    equal to each occupy positions ``lo`` to ``hi - 1``. Every variant returns
    the same spans for finite values; they differ only in speed by device and
    torch version. Spans of NaN values are arbitrary and may be empty.
    """
    import torch

    if sorted_obs.device.type != "mps" or mps_native_kernels():
        return lambda idx, values: (
            torch.searchsorted(sorted_obs, values),
            torch.searchsorted(sorted_obs, values, right=True),
        )
    if _mps_has_cummax():
        first, end = _tie_bounds_by_scan(sorted_obs)
        return lambda idx, values: (
            first.gather(1, idx).long(), end.gather(1, idx).long()
        )

    run, bounds = _tie_runs(sorted_obs)

    def span(idx, values):
        r = run.gather(1, idx)
        return bounds.gather(1, r), bounds.gather(1, r + 1)

    return span


def _mps_has_cummax():
    """Whether this torch is new enough to rely on ``cummax`` on MPS.

    2.11 is the oldest version it was verified on; earlier ones use ``_tie_runs``.
    """
    import torch

    return torch.torch_version.TorchVersion(torch.__version__) >= (2, 11)


def _tie_bounds_by_scan(sorted_obs):
    """``(first, end)``, each (m, n): the run of values equal to the one at each
    position spans positions ``first`` to ``end - 1``."""
    import torch

    m, n = sorted_obs.shape
    device = sorted_obs.device
    pos = torch.arange(n, device=device, dtype=torch.int32).expand(m, n)
    changes = sorted_obs[:, 1:] != sorted_obs[:, :-1]
    edge = torch.ones((m, 1), dtype=torch.bool, device=device)

    def last_start(is_start):
        return torch.cummax(torch.where(is_start, pos, 0), dim=1).values

    first = last_start(torch.cat([edge, changes], dim=1))
    # Run ends are run starts of the reversed row.
    end = n - last_start(torch.cat([edge, changes.flip(1)], dim=1)).flip(1)
    return first, end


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
    predictions. Observed values equal to the prediction count as before it on
    MPS (``side='right'``) and as after it elsewhere (``side='left'``).

    Device bridge: ``searchsorted`` is fast on CUDA and, from torch 2.13, on MPS.
    Earlier MPS builds are pathologically slow at it (~1136x CUDA at n=20k), so
    there the same ranks are rebuilt from one combined stable sort + ``cumsum``
    + scatter-back (all MPS-fast primitives).

    Keep ``right=True`` on MPS. The combined sort puts observed values before
    equal predictions, so it is a ``side='right'`` rank, and ``right=True``
    reproduces it exactly. The donor's *distribution* does not depend on the
    side, but the individual draws do. An earlier switch to native
    ``searchsorted`` with the default ``side='left'`` was reverted (2026-08-12):
    on heavily tied survey data it changed the chained-equations trajectory, and
    float32 mixed-type fits (CSES and GSS at n=10k, m=20, maxit=10) then ended in
    non-finite refusals that the combined sort's trajectory completes.
    """
    import torch

    if sorted_obs.device.type != "mps":
        return torch.searchsorted(sorted_obs, yhat_mis)
    if mps_native_kernels() or is_naive("searchsorted"):
        return torch.searchsorted(sorted_obs, yhat_mis, right=True)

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
