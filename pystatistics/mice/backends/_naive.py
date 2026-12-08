"""
Ablation switches that turn off the GPU MICE backend's Apple-silicon workarounds.

The GPU backend carries three reformulations that exist because of how Apple's
Metal (MPS) backend performs; each leaves the imputations unchanged within
FP32 tolerance (the donor search excepted, see below) and makes the sweep
faster on MPS. To measure what each buys, the environment variable
``PYSTATISTICS_MICE_NAIVE`` switches them off, as a comma-separated list of:

``tri_solve``
    Apply the inverse of each Cholesky factor with ``torch.linalg.
    solve_triangular`` on every device, instead of inverting it by the
    matmul-only series on MPS.
``searchsorted``
    Find each missing value's rank among the observed predictions with native
    ``torch.searchsorted`` on every device, instead of the sort-based merge
    rank on MPS. On heavily tied data the two seed the donor windows
    differently, so this one changes the imputations (to another valid draw),
    not only the run time.
``sync``
    Check the batched Cholesky factorizations of the ``norm`` / ``pmm`` draw
    and the ``polyreg`` fit on the host, one GPU-to-CPU synchronization per
    factorization attempt, instead of relying on the single non-finite check
    at the end of the sweep. The factors, and so the imputations, are
    unchanged. Applies on any GPU, not only MPS.
``all``
    All of the above.

Unset or empty means none: the default, optimized path. An unknown name raises
``ValueError``. The variable is read on every use, so it can be changed between
runs in one process. This is for benchmarking only and is not a public API.
"""

from __future__ import annotations

import os

ENV_VAR = "PYSTATISTICS_MICE_NAIVE"
SWITCHES = frozenset({"tri_solve", "searchsorted", "sync"})


def naive_switches() -> frozenset[str]:
    """The switches named in ``PYSTATISTICS_MICE_NAIVE``, validated."""
    raw = os.environ.get(ENV_VAR, "")
    names = {t.strip() for t in raw.split(",") if t.strip()}
    if "all" in names:
        return SWITCHES
    unknown = names - SWITCHES
    if unknown:
        raise ValueError(
            f"{ENV_VAR} names unknown switch(es) {sorted(unknown)}; "
            f"valid: {sorted(SWITCHES | {'all'})}"
        )
    return frozenset(names)


def is_naive(switch: str) -> bool:
    """Whether ``switch`` (one of :data:`SWITCHES`) is turned on."""
    if switch not in SWITCHES:
        raise ValueError(f"unknown naive switch {switch!r}")
    return switch in naive_switches()
