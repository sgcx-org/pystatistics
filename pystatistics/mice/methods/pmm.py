"""
``pmm`` — predictive mean matching (R mice's default for numeric columns).

Semi-parametric imputation: fit a Bayesian linear regression, compute fitted
values for both observed and missing rows, then impute each missing value by
copying a *real observed value* whose fitted value is among the ``k`` closest to
the missing row's fitted value (one donor chosen at random, with ties in
distance broken at random separately for each missing value).

Because every imputed value is an actually-observed value, PMM respects the
empirical distribution (bounds, skew, discreteness) of the column — which is why
the issue specifically asks for it as the R-faithful numeric default.

Match type 1 (R's default): observed fitted values use the point estimate
``beta_hat``; missing fitted values use the posterior draw ``beta*``. This pairs
a stable target metric with between-imputation variability, the combination that
gives PMM its correct multiple-imputation behaviour.
"""

from __future__ import annotations

import numpy as np

from pystatistics.core.exceptions import NumericalError
from pystatistics.mice.methods._linreg import bayes_linreg_draw
from pystatistics.mice.methods.registry import register

# R mice default donor count.
_DEFAULT_DONORS = 5


class PMMMethod:
    """Predictive mean matching (conforms to ImputationMethod)."""

    name = "pmm"
    target_kind = "numeric"

    def __init__(self, donors: int = _DEFAULT_DONORS):
        if donors < 1:
            from pystatistics.core.exceptions import ValidationError
            raise ValidationError(f"donors must be >= 1, got {donors}")
        self.donors = donors

    def impute(
        self,
        y_obs: np.ndarray,
        X_obs: np.ndarray,
        X_mis: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        draw = bayes_linreg_draw(y_obs, X_obs, rng)
        yhat_obs = draw.predict_hat(X_obs)   # beta_hat (matchtype=1)
        yhat_mis = draw.predict_draw(X_mis)  # beta*    (matchtype=1)

        donor_idx = _match_donors(yhat_mis, yhat_obs, self.donors, rng)
        return y_obs[donor_idx]


def _match_donors(
    yhat_mis: np.ndarray,
    yhat_obs: np.ndarray,
    donors: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """For each missing fitted value, pick one of its ``k`` nearest observed
    fitted values at random, ties broken at random; return observed-row indices.

    Scales like R's ``mice`` matcher: sort the observed fitted values once, then
    for each missing value search a small window around its insertion point
    instead of forming the full ``(n_mis, n_obs)`` distance matrix. Cost is
    ``O((n_obs + n_mis) log n_obs + n_mis·k)`` time and ``O(n_mis·k)`` memory.

    In a sorted array, ``k`` nearest neighbours of a query always lie in the
    block ``[pos-k, pos+k-1]`` around the insertion point ``pos``, so a
    width-``2k`` window yields the ``k`` smallest *distances* exactly. It need
    not contain every *donor* at those distances: a run of tied donors can
    extend past it. So the window only selects a distance (that of a uniformly
    chosen one of the ``k`` nearest), and the donor is then drawn uniformly from
    all donors at that distance. That is the same distribution as breaking ties
    at random, independently for each missing value, and does not depend on the
    order of the observed rows.

    Raises ``NumericalError`` if any fitted value is non-finite: distances, and
    hence nearest donors, are then undefined.
    """
    if not (np.isfinite(yhat_obs).all() and np.isfinite(yhat_mis).all()):
        raise NumericalError(
            "pmm: non-finite predicted values; cannot match donors. "
            "Check the predictors for non-finite or extremely large values."
        )
    n_obs = yhat_obs.shape[0]
    n_mis = yhat_mis.shape[0]
    k = min(donors, n_obs)

    # Sort donor predictions once; keep the map back to original obs rows.
    order = np.argsort(yhat_obs, kind="stable")
    sorted_obs = yhat_obs[order]

    # Insertion point of each missing prediction into the sorted donors.
    pos = np.searchsorted(sorted_obs, yhat_mis)

    # Window guaranteed to contain the k smallest distances.
    w = min(2 * k, n_obs)
    start = np.clip(pos - k, 0, n_obs - w)                  # (n_mis,)
    win = start[:, None] + np.arange(w)[None, :]            # (n_mis, w) sorted-idx
    cand = sorted_obs[win]                                  # (n_mis, w)
    dist = np.abs(cand - yhat_mis[:, None])                 # (n_mis, w)

    # k smallest distances within the window (unordered within the k).
    if k < w:
        knn = np.argpartition(dist, k - 1, axis=1)[:, :k]   # (n_mis, k) window cols
    else:
        knn = np.broadcast_to(np.arange(w), (n_mis, w))

    rows = np.arange(n_mis)
    pick = rng.integers(0, k, size=n_mis)                   # one neighbour per row
    col = knn[rows, pick]
    chosen = win[rows, col]                                 # idx into sorted_obs
    chosen_dist = dist[rows, col]                           # (n_mis,)

    # Common case, no ties to break. If no observed prediction repeats, the only
    # possible tie is with one donor equally far on the other side of the query,
    # and the window holds it. (A repeated value could extend past the window.)
    changes = sorted_obs[1:] != sorted_obs[:-1]
    if changes.all():
        n_at_dist = np.count_nonzero(dist == chosen_dist[:, None], axis=1)
        if (n_at_dist == 1).all():
            return order[chosen]

    # Donors at the chosen distance: the run of equal values around ``chosen``,
    # plus possibly one run equally far away on the other side of the query. The
    # strictly closer donors (all in the window) lie contiguously between them.
    bounds = np.flatnonzero(np.r_[True, changes, True])
    run = np.repeat(np.arange(bounds.size - 1), np.diff(bounds))
    lo, hi = bounds[run[chosen]], bounds[run[chosen] + 1]
    n_closer = np.count_nonzero(dist < chosen_dist[:, None], axis=1)
    is_below = sorted_obs[chosen] <= yhat_mis
    other = np.where(is_below, hi + n_closer, lo - n_closer - 1)
    in_range = (other >= 0) & (other < n_obs)
    other = np.where(in_range, other, 0)
    two_sided = in_range & (np.abs(sorted_obs[other] - yhat_mis) == chosen_dist)
    lo2 = bounds[run[other]]
    n_own = hi - lo
    n_tied = n_own + np.where(two_sided, bounds[run[other] + 1] - lo2, 0)

    # Uniform draw over the tied donors. Rows with a single candidate need no
    # draw, so data without ties consumes no extra randomness.
    offset = np.zeros(n_mis, dtype=np.intp)
    multi = n_tied > 1
    if multi.any():
        offset[multi] = rng.integers(0, n_tied[multi])
    final = np.where(offset < n_own, lo + offset, lo2 + offset - n_own)
    return order[final]                                     # back to original rows


register(PMMMethod())
