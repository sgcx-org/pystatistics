# Unreleased Changes

> This file tracks all changes since the last stable release.
> Updated by whoever makes a change, on whatever machine.
> Synced via git so all sessions (Mac, Linux, etc.) see the same state.
>
> When ready to release, run: `python .release/release.py --status`
> and follow the manual release flow in the script docstring.

## Changes

- **multinom: separated data now fails loud on every platform.** On completely
  or quasi separated data the observed information collapses to roundoff level
  (entries ~1e-8 against a design Gram of ~1e2), and the old gate — Cholesky
  failure — passed or failed depending on the BLAS: it raised
  `NotPositiveDefiniteError` on macOS (Accelerate) but on Linux (MKL) returned
  variances of ~1e12. The gate now also rejects an information matrix whose
  smallest eigenvalue relative to the design (`λ_min` of the information whitened
  by `I ⊗ XᵀX`, an effective variance weight in [0, 1], invariant to column
  scale and sample size) is at or below `sqrt(eps)` ≈ 1.5e-8, and the error
  carries that value in `min_eigenvalue`. Across the multinomial tests,
  identified fits sit at ≥ 2.7e-3 and separated ones at ~1e-14 on both
  platforms. **Behavior change:** a separated fit that used to return
  meaningless standard errors on macOS now raises there too; the accuracy-test
  fixture, which was itself separable, gains six swapped labels.
