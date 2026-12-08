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
