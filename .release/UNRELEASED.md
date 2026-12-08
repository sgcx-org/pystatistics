# Unreleased Changes

> This file tracks all changes since the last stable release.
> Updated by whoever makes a change, on whatever machine.
> Synced via git so all sessions (Mac, Linux, etc.) see the same state.
>
> When ready to release, run: `python .release/release.py --status`
> and follow the manual release flow in the script docstring.

## Changes

### Added — coefficient covariance (`vcov`) on regression-type models (target 8.1.0)

Every regression-type Solution now exposes the coefficient covariance matrix as
a `.vcov` property, labelled by a new `.parameter_names` tuple, with
`standard_errors == sqrt(diag(vcov))` exactly. `.vcov` refuses loudly
(`SingularMatrixError`, or `ValidationError` for a fit where a covariance does
not apply) rather than returning a pseudo-inverse, zeros or NaN.

- **Linear models** (`regression.fit`): `sigma^2 (X'WX)^{-1}` from the fit's
  pivoted QR factor (a float64 Gram matrix on GPU backends); R's `vcov(lm)`,
  weighted fits included. Raises for rank-deficient, penalized (`ridge`) and
  zero-residual-df fits.
- **GLMs**: `dispersion * (X'WX)^{-1}` at the final IRLS weights; R's
  `vcov(glm)` for gaussian, binomial (logit, probit), Poisson, Gamma and
  inverse Gaussian, weighted fits included. Raises for rank-deficient and
  penalized fits.
- **Cox models** (`survival.coxph`): the inverse observed information, or the
  Lin–Wei sandwich for `robust=True` / `cluster=` fits (as R's `vcov(coxph)`),
  with the model-based matrix as `.naive_vcov`. Validated with Efron and
  Breslow ties, strata, robust, clustered and counting-process fits. Raises
  when there are no events or the information is singular.
- **Mixed models** (`mixed.lmm`, `mixed.glmm`): the fixed-effect covariance.
  LMM matches lme4's `vcov(lmer)` (REML and ML, random slopes, crossed
  factors). GLMM is the Laplace covariance at the conditional mode, lme4's
  `vcov(glmer, use.hessian = FALSE)`; lme4's default (`use.hessian = TRUE`,
  a finite-difference Hessian over variance parameters and fixed effects
  jointly) is a different estimator and can differ noticeably. Raises when the
  fixed effects are collinear (previously only the standard errors were
  reported, via a pseudo-inverse; they still are).
- **GAMs** (`gam.gam`): the Bayesian posterior covariance `Vp`, mgcv's default
  `vcov(gam)` (not the frequentist `Ve`, nor the sp-corrected `Vc`), over the
  parametric and all smooth-basis coefficients, labelled as mgcv does
  (`s(x).1`, ...). Matches mgcv to ~1e-14 at the same smoothing parameters.
  Raises for a rank-deficient penalized fit. `.covariance` (the same matrix,
  zero-padded for dropped coordinates) is unchanged; prefer `.vcov`.

R references are stored as JSON with their generating scripts:
`tests/{regression,survival,mixed,gam}/references/generate_vcov_fixtures.R`.

### Fixed

- **Gamma GLM dispersion now matches R.** The Gamma family estimated its
  dispersion as `deviance / df_residual`; R's `summary.glm` (and `vcov`,
  `cooks.distance`, `rstandard`) uses the Pearson estimate
  `sum(w (y - mu)^2 / mu^2) / df_residual`. Gamma GLM `.dispersion`,
  standard errors, Wald statistics and intervals, Cook's distance and
  standardized residuals change accordingly (standard errors by a few percent on the test data).
  AIC/BIC are unaffected. The R reference generator for the weights/offset
  fixtures had hand-computed the same deviance-based value; it now uses
  Pearson and the two Gamma cases were regenerated.
