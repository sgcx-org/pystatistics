# Unreleased Changes

> This file tracks all changes since the last stable release.
> Updated by whoever makes a change, on whatever machine.
> Synced via git so all sessions (Mac, Linux, etc.) see the same state.
>
> When ready to release, run: `python .release/release.py --status`
> and follow the manual release flow in the script docstring.

## Changes

### Changed — MICE penalties are scale-equivariant (target 8.2.0)

- **MICE: the stabilising penalties are now scale-equivariant (imputations
  change on data whose columns differ in scale).** Up to 7.0.0 every
  conditional model used one scalar penalty set by the mean column magnitude,
  so rescaling a predictor (e.g. income in dollars vs. thousands) changed the
  imputations, and on scale-heterogeneous data the small-scale coefficients
  and the intercept were shrunk by orders of magnitude more than intended. In
  a coverage study (n=1000, p=6, columns on scales 1e-3 to 1e3) 95% intervals
  from `norm`/`pmm` imputations covered only 8–42% of the time, while R `mice`
  covered 95%; on unit-scale data both covered 95%.
  - `norm` / `pmm` (`mice/methods/_linreg.py`, `mice/backends/_gpu_linreg.py`):
    the Gaussian posterior draw now uses the per-coefficient ridge
    `rho * Diag(X'X)` (rho = 1e-5, as R's `estimice` fallback) instead of
    `rho * mean(diag(X'X)) * I`, solved in column-equilibrated coordinates so
    the FP32 GPU path stays well conditioned on any column scaling. On a design
    with columns scaled 1e-3 to 1e3 the point estimate now matches least
    squares to ~1e-5 relative (FP64 and FP32); the old ridge moved the
    intercept from -2.5 to ~0. New module `mice/methods/_ridge.py`.
  - `logreg` / `polyreg` / `polr` (CPU in `mice/methods/`, GPU in
    `mice/backends/_gpu_{logreg,polyreg,polr}.py`): the slopes now carry a
    weakly-informative Normal(0, 2.5^2) prior on the units of Gelman et al.
    (2008) — two-valued predictors per unit range, others per 2 sd — instead
    of `1e-5 * mean column second moment * n`. It is scale-equivariant, its
    influence on well-identified slopes is O(1/n), and a 0/1 dummy always gets
    the same strength however rare it is, so (quasi-)completely separated fits
    stay finite with bounded posterior draws. (A sum-of-squares ridge is also
    equivariant but vanishes on rare dummies; it was tried and broke
    separation handling.) Normal rather than Gelman's recommended Cauchy keeps
    the penalised Newton objective convex; intercepts are treated as before.
    New modules `mice/methods/_glm_prior.py`, `mice/backends/_gpu_glm_prior.py`.
  - Impact: on unit-scale data imputations change only slightly; on data with
    columns on different scales they change substantially and now no longer
    depend on the units the columns are recorded in. Separated categorical
    fits are less over-dispersed: on a complete-separation fixture the
    imputations reproduce the deterministic class 99–100% of the time.
  - Tests: new `tests/mice/test_scale_equivariance.py` (equivariance of every
    model, scaled-design accuracy, zero columns, prior units, torch mirrors).
    `test_polyreg_ridge_characterization.py`'s separation test now checks
    agreement with the true classes (its fixture's missing rows are all class
    0, so the observed marginal was the wrong target); the polr GPU-vs-CPU
    tests compare against the same penalised CPU objective.

- Re-validated against R `mice` 3.19.0 on scale-heterogeneous mixed data
  (150 replicates, n=600, predictors on scales 1e3 / 0.1 / 1, a binary, a
  3-class nominal and a 4-level ordinal each 30% MCAR; m=10, maxit=10; pooled
  logistic regression of the binary on the predictors). 95% coverage of the
  slopes: R 0.93/0.96/0.94; this release 0.93/0.95/0.94 on CPU and
  0.91/0.95/0.93 on MPS; 8.1.0 0.82/0.19/0.76 (the 0.1-scale slope biased
  34% toward zero). Imputation accuracy against the held-out truth: nominal
  R 0.474, now 0.469 (8.1.0: 0.383); ordinal R 0.407, now 0.405 (8.1.0:
  0.348). At scale 1e-3 R itself drops the predictor from every model as
  near-constant (logged event), so R is no reference there.

### Added — `PYSTATISTICS_MICE_NAIVE` ablation switches (target 8.2.0)

For benchmarking the GPU MICE backend's Apple-silicon workarounds (the gpu-mice
paper's MPS before/after table). `PYSTATISTICS_MICE_NAIVE` is a comma-separated
list of switches, each turning one workaround off; unset means the optimized
default, `all` turns all three off, and an unknown name raises `ValueError`.
Documented in `mice/backends/_naive.py`; not a public API.

- `tri_solve`: apply Cholesky-factor inverses with `torch.linalg.solve_triangular`
  on MPS instead of the matmul-series inverse (`_gpu_spd.py`, `_gpu_linreg.py`).
- `searchsorted`: native `torch.searchsorted` for the PMM donor rank on MPS
  instead of the merge rank (`_gpu_methods._insertion_rank`). On heavily tied
  data this seeds the donor windows differently, so the imputations change,
  not only the run time.
- `sync`: a host check after every batched Cholesky attempt in the norm/pmm
  draw and the polyreg fit (`_gpu_linreg._cholesky_ridged`), instead of relying
  on the end-of-sweep non-finite guard alone. Factors and imputations are
  unchanged; applies on any GPU.
- Tests: `tests/mice/test_naive_switches.py` (parsing; factor identity under
  `sync` on CPU and MPS; `tri_solve` bypasses the series inverse; `searchsorted`
  equals native; end-to-end runs per switch).
