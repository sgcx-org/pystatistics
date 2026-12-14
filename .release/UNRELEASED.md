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
- **mice (GPU, MPS): the survey-scale MPS warning is back on for torch 2.14.**
  `mps_misread_status()` now classifies every 2.14 build as `'affected'`
  (2.15+ remains `'mitigated'`, which has not been verified on a real
  survey-scale run). Torch 2.14.1 passed the canary but still corrupted the real
  BRFSS n=50k run on an M2 Max. The warning no longer recommends installing a
  newer torch as a remedy. README known-issue note, `docs/GPU_NOTES.md` and
  the release checklist are updated to match.
- **mice (GPU, MPS): logreg refactors suspicious FP32 Gram factors from a
  host-FP64 recompute** (`_gpu_logreg._factor_gram`). The penalised logistic
  Gram is positive definite, so an FP32 chain that fails to factor on the first
  try has a wrong device copy (FP32 accumulation, or the MPS matmul misread).
  Before, Levenberg-Marquardt damping escalated until that wrong matrix
  factored, which gave a finite but distorted fit and a too-narrow posterior,
  invisible to every guard. Those chains now get the exact FP64 factor. Chains
  that factor on the first try are bit-identical, and CUDA/CPU (FP64) are
  unaffected. Chains that previously needed FP32 damping draw slightly
  differently (more accurately). Tests: `tests/mice/test_gpu_logreg_refactor.py`.
