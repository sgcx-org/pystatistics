# Unreleased Changes

> This file tracks all changes since the last stable release.
> Updated by whoever makes a change, on whatever machine.
> Synced via git so all sessions (Mac, Linux, etc.) see the same state.
>
> When ready to release, run: `python .release/release.py --status`
> and follow the manual release flow in the script docstring.

## Changes

- **mice (GPU, MPS): polyreg no longer refuses a run when one chain's Hessian
  factor fails in FP32.** `_gpu_polyreg._factor_hessian` recomputes the failed
  chains' penalised Hessians on the host in float64 and factors them there;
  healthy chains are untouched (bit-identical), a genuinely degenerate Hessian
  still yields the NaN factor the end-of-sweep guard raises on, and CUDA/CPU
  (FP64 discrete fits) are unaffected. Cause: on an Apple M2 Max with torch
  2.14.1 the MPS allocator-state matmul misread (docs/GPU_NOTES.md) still
  occurs. It handed the Newton loop a wrong, indefinite Hessian for the last
  chain (BRFSS n=50k, m=20, `marital`), which made GPU MICE fail with
  "non-finite imputations" in most runs of that cell. Tests:
  `tests/mice/test_gpu_polyreg_refactor.py`.
