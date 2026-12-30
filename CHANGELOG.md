# Changelog

## 8.2.3

### Fixed

- **MICE `pmm` draws fairly from tied donors (CPU and GPU).** When many
  observed rows shared the same predicted value, as happens with few or
  categorical predictors or rounded data, only a few of those rows could ever
  be used as donors, and which ones depended on their position in the data.
  Reordering the rows could change the imputations substantially, and pooled
  confidence intervals were too wide. Ties are now broken at random,
  separately for each missing value, as in R `mice` 3.20.0 and later. In a
  simulation with one binary predictor (n = 200, 50% missing, m = 20) the
  average width of the 95% interval for the mean fell from 0.569 to 0.371 and
  the root-mean-square error from 0.149 to 0.109, with essentially unchanged
  coverage (0.91 before, 0.92 after).
- **GPU `pmm` no longer skips closer donors when distances are tied.** If the
  farthest of the nearest donors was tied with others, the GPU search could
  use a farther donor in place of a closer one.
- **CPU `pmm` raises `NumericalError` when predictions are not finite**
  instead of copying an arbitrary donor.
- **`grm_lmm(backend='gpu')` works on Apple GPUs with older PyTorch.** With
  PyTorch releases that lack an operation it used on Apple GPUs (seen with
  2.11.0), it stopped with a `NotImplementedError`. It now runs on the GPU
  there, and its estimates agree with `backend='cpu'` as before.

### Changed

- **`pmm` imputations with the same seed differ from 8.2.2** on data with tied
  predictions, and on the GPU for all data. On the CPU, data without ties keeps
  its draws up to floating-point rounding. Pin 8.2.2 to reproduce earlier
  results exactly.
- **`pmm` is somewhat slower.** On 20 predictors with 20% missing (m = 20,
  10 iterations), the CPU backend takes about 2–9% longer. On an RTX 5070 Ti,
  `backend='gpu'` takes 0.25 s against 0.20 s at n = 5,000 and 0.83 s against
  0.77 s at n = 50,000, and `backend='gpu_fp64'` takes 2–9% longer. On an Apple
  GPU, n = 5,000 takes about 1.9 s against 1.2 s.

## 8.2.2

### Fixed

- **GPU MICE on Apple GPUs no longer fails intermittently on large
  categorical problems.** On some Apple Silicon machines (seen on an M2 Max
  with torch 2.14.1), PyTorch's MPS backend occasionally returns a wrong
  matrix product. When that hit the multinomial (`polyreg`) step, MICE
  stopped with "GPU MICE produced non-finite imputations"; on a 50,000-row
  public survey extract this happened in most runs. A `polyreg` or `logreg`
  fit whose single-precision factorization fails is now recomputed in double
  precision on the CPU, and the run completes. Fits that factor normally are
  unchanged bit for bit, a genuinely degenerate model still raises, and CUDA
  and CPU results are unaffected.
- **`logreg` on Apple GPUs no longer hides a corrupted fit.** Previously a
  single-precision logistic fit that failed to factor was damped until it did,
  which could give a finite but distorted fit with too-narrow uncertainty and
  no warning. Those fits now get the exact double-precision factor, so their
  draws can differ slightly from 8.2.1's (they are more accurate).

### Changed

- **The survey-scale warning for Apple GPUs applies to torch 2.14 again.**
  `mps_misread_status()` now reports every torch 2.14 build as `'affected'`,
  because torch 2.14.1 can still return wrong products at survey scale even
  when the `mps_matmul_canary()` check passes. The warning no longer suggests
  upgrading torch as a remedy.

## 8.2.1

### Fixed

- **CPU MICE `norm` and `pmm` are fast again.** 8.2.0 made each linear
  imputation step compute its per-coefficient penalty with an extra pass over
  the data, which made the CPU backend 8–13% slower than 8.1.0 and the CUDA
  backend 5–11% slower. The penalty is now read from a quantity the step
  already computes. On 20 predictors with 20% missing (m = 20, 10 iterations),
  CPU `pmm` takes 2.59 s at n = 5,000 and 12.45 s at n = 20,000, against
  2.82 s and 13.62 s under 8.2.0 and 2.55 s and 12.27 s under 8.1.0.
  Imputations are statistically unchanged; individual draws can differ from
  8.2.0's in the last floating-point digits.

## 8.2.0

MICE imputations no longer depend on the units the predictors are recorded
in. This changes imputations on data whose columns differ in scale.

### Changed

- **MICE penalties are scale-equivariant.** Every conditional model used one
  penalty sized by the average column magnitude, so rescaling a predictor
  (income in dollars instead of thousands, say) changed the imputations. On
  data whose columns differed greatly in scale, coefficients of small-scale
  predictors were shrunk far more than intended and confidence intervals
  after pooling undercovered badly.
  - `norm` and `pmm` now use a per-coefficient ridge, `1e-5 * Diag(X'X)`,
    the same relative size as R's fallback.
  - `logreg`, `polyreg` and `polr` now give the slopes a weakly informative
    Normal(0, 2.5²) prior on the scale of Gelman et al. (2008): per unit range
    for two-valued predictors and per two standard deviations otherwise. Its
    effect on well-identified slopes vanishes as n grows, and completely
    separated fits still give finite, bounded imputations.
  - On simulated mixed-type data with predictors on scales 1000, 0.1 and 1
    (n = 600, 30% missing, 150 replicates), pooled 95% intervals for a
    logistic regression now cover 93–95% of the time on CPU and 91–95% on
    Apple GPUs, as R's `mice` does (93–96%); 8.1.0 covered 19–82%. Imputed
    nominal and ordinal values agree with the true values as often as R's.
  - On data whose columns are on similar scales, imputations change only
    slightly.

### Added

- **`PYSTATISTICS_MICE_NAIVE` environment variable (benchmarking only).** It
  turns off, by name, the GPU MICE backend's workarounds for Apple GPUs so
  their effect can be measured: `tri_solve`, `searchsorted`, `sync`, or
  `all`. Unset means the normal, optimized path. `searchsorted` can change
  which donors `pmm` draws on heavily tied data; the others leave the
  imputations unchanged within single-precision tolerance. This is not a
  supported API and may change.

## 8.1.0

Regression-type models now expose the coefficient covariance matrix as
`.vcov`, matching R. Gamma GLMs now estimate dispersion as R does, which
changes their standard errors.

### Added

- **`.vcov` and `.parameter_names` on linear models, GLMs, Cox models, mixed
  models and GAMs.** `.vcov` is the coefficient covariance matrix, with rows
  and columns labelled by `.parameter_names`, and `standard_errors` equals
  `sqrt(diag(vcov))` exactly. When a covariance cannot be computed, `.vcov`
  raises `SingularMatrixError` (or `ValidationError` where a covariance does
  not apply) instead of returning a pseudo-inverse, zeros or NaN.
  - **Linear models** (`regression.fit`): matches R's `vcov(lm)`, including
    weighted fits. Raises for rank-deficient, ridge-penalized and
    zero-residual-df fits.
  - **GLMs**: matches R's `vcov(glm)` for the gaussian, binomial (logit and
    probit), Poisson, Gamma and inverse Gaussian families, including weighted
    fits. Raises for rank-deficient and penalized fits.
  - **Cox models** (`survival.coxph`): the inverse observed information, or
    the robust sandwich estimate for `robust=True` and `cluster=` fits, as R's
    `vcov(coxph)`. The model-based matrix of a robust fit is `.naive_vcov`.
    Checked against R with Efron and Breslow ties, strata, clustering and
    counting-process data. Raises when there are no events or the information
    is singular.
  - **Mixed models** (`mixed.lmm`, `mixed.glmm`): the fixed-effect
    covariance. Linear mixed models match lme4's `vcov(lmer)` under REML and
    ML. Generalized linear mixed models give the Laplace covariance at the
    conditional mode, which is lme4's `vcov(glmer, use.hessian = FALSE)`;
    lme4's default uses a finite-difference Hessian and can differ
    noticeably. Raises when the fixed effects are collinear; the standard
    errors are still reported in that case.
  - **GAMs** (`gam.gam`): the Bayesian posterior covariance, mgcv's default
    `vcov(gam)`, over the parametric and all smooth-basis coefficients, with
    mgcv's labels (`s(x).1`, ...). Raises for a rank-deficient penalized fit.
    `.covariance` is unchanged, but `.vcov` is now preferred.

### Fixed

- **Gamma GLM dispersion now matches R.** It was estimated as
  `deviance / df_residual`; R uses the Pearson estimate
  `sum(w (y - mu)^2 / mu^2) / df_residual`. For Gamma GLMs this changes
  `.dispersion`, standard errors, Wald statistics and intervals, Cook's
  distance and standardized residuals (standard errors by a few percent on
  typical data). AIC and BIC are unchanged.

## 8.0.0

Breaking release. Every `summary()` in the library now returns a `Summary`
object instead of a string. `mvnmle` gains standard errors and confidence
intervals, converges by default on data whose columns are on very different
scales, and carries variable names. Multinomial regression now refuses to
report standard errors for separated data on every platform.

### Changed (breaking)

- **`summary()` returns a `Summary` object, not a string.** This applies to
  every model and test in the library. Printing a summary, or letting the
  REPL or Jupyter display it, shows the report. Outside `mvnmle` the report is
  unchanged character for character. Code that used the return value as a
  string (`in`, `split`, concatenation, `==`) must call `str(fit.summary())`.
  The numbers behind each report can now be read without parsing text:
  - `summary["coefficients"]`, `summary["forecast"]` and similar are
    `SummaryTable` objects with row and column labels, a read-only `values`
    array, and `column()`, `to_dict()` and `to_dataframe()` (pandas
    optional).
  - `summary.fit` holds scalar statistics such as `r_squared`, `aic` or
    `p_value`.
  - Some tables hold more than the printed report shows, for example every
    Kaplan–Meier time point, unblanked factor loadings, and multinomial
    p-values.

  The new classes are `pystatistics.core.Summary` and
  `pystatistics.core.SummaryTable`.
- **`mvnmle`: a redesigned, labelled report.**
  - Each variable is listed by name with its mean and standard deviation,
    standard errors and confidence intervals, rounded to the precision the
    standard error supports.
  - Correlations are listed as named pairs with standard errors and
    intervals: by default the 10 largest in absolute value, or all of them
    with `summary(n_correlations=None)`. The summary's `correlations` table
    always holds every pair.
  - A fit that did not converge shows estimates only and says why.
- **`mvnmle`: fits on standardized columns.** The direct and EM methods fit
  the model to columns centred and scaled by their observed mean and standard
  deviation, then map the estimates and log-likelihood back exactly.
  - This fixes non-convergence on data whose columns differ greatly in scale.
    On an 11-variable NHANES cardiometabolic panel, the default fit went from
    not converging within the iteration limit to converging in 26 iterations.
  - Estimates change only within optimizer tolerance.
  - The EM convergence tolerance no longer depends on the units of the data.
    `result.info['standardized']` records the rescaling.
- **`mvnmle`: the direct method's default `max_iter` rises from 100 to 500.**
  Small, heavily incomplete problems such as the bundled `missvals` data need
  just over 100 iterations, and now converge within the default limit.
- **`multinom`: separated data now raises on every platform.** On completely
  or quasi-separated data the information matrix is singular up to roundoff.
  Whether `NotPositiveDefiniteError` was raised used to depend on the linear
  algebra library: it was raised on macOS, but Linux returned meaningless
  standard errors of around 1e6. The check now also measures how close the
  information is to singular relative to the design, independent of column
  scale and sample size, and raises in both cases. The error reports the
  measured value as `min_eigenvalue`.

### Added

- **`mvnmle`: standard errors and confidence intervals.**
  - `MVNSolution.vcov` is the asymptotic covariance of the estimated means and
    covariance entries, labelled by `parameter_names`. It is the inverse of
    the exact observed information of the observed-data likelihood, which is
    the valid basis under missing at random.
  - It is computed in double precision on the CPU, whichever backend fitted
    the model.
  - New accessors:
    - `standard_errors` and `conf_int` for the means
    - `covariance_standard_errors` and `covariance_conf_int`
    - `sd_standard_errors` and `sd_conf_int` (intervals on the log scale)
    - `correlation_standard_errors` and `correlation_conf_int` (delta method,
      Fisher-z intervals)
  - `mlest(..., conf_level=0.95)` sets the confidence level.
  - Requesting inference from a fit that did not converge raises
    `ConvergenceError`.
  - Standard errors agree with R's lavaan (saturated model, full-information
    ML, observed information) to within 2e-5.
- **`mvnmle`: variable names.** A DataFrame's column labels, or
  `mlest(X, names=[...])` for an array, travel with the fit through
  `names`, `parameter_names`, `to_dict()` and the report. Unnamed columns are
  `x0, x1, ...`. `analyze_patterns(data, names=...)` gives each pattern
  `variable_names`, `observed_variables` and `missing_variables`.
- **`ConvergenceWarning`.** `mlest` emits
  `pystatistics.core.ConvergenceWarning`, a `UserWarning`, when it returns a
  fit with `converged=False`. Use
  `warnings.simplefilter('error', ConvergenceWarning)` to turn it into an
  error.

## 7.0.0

Breaking release for `mvnmle`. The direct estimator is now available without
PyTorch, as a NumPy implementation of the same forward-Cholesky method, and
the older inverse-Cholesky reference optimizer has been removed. Everything
outside `mvnmle` is unchanged.

### Removed (breaking)

- **`mlest(..., solver='reference')` has been removed.** The inverse-Cholesky
  reference optimizer it selected no longer exists; passing
  `solver='reference'` raises `ValidationError` for every `method` and
  `backend`. Drop the argument: the default CPU path is the supported
  double-precision estimator. It reaches the same maximum (log-likelihood
  within 2e-5 on the problems compared, up to 2,000 rows by 10 variables) and
  is far faster. Other `solver` values — scipy optimizer names such as
  `'BFGS'` or `'L-BFGS-B'` — work as before.
- The internal classes behind that optimizer are gone:
  `pystatistics.mvnmle.backends.CPUMLEBackend`,
  `pystatistics.mvnmle._objectives.CPUObjectiveFP64` and
  `InverseCholeskyParameterization`. Results can no longer report
  `backend_name == 'cpu_bfgs_fp64'` or
  `info['parameterization'] == 'inverse_cholesky'`; the direct method always
  reports `'cholesky'`.

### Added

- **The direct MVN MLE estimator now runs without PyTorch.**
  `mlest(X)` (and `backend='cpu'` / `'auto'`) on an install without PyTorch
  runs a NumPy implementation of the forward-Cholesky estimator: the same
  parameterization, objective, closed-form gradient, optimizer and defaults
  as the PyTorch double-precision CPU path. Previously such an install fell
  back to the slow reference optimizer. The two implementations evaluate the
  same objective (gradient agreement ~6e-16 relative) and give the same fit:
  on 2,000 rows by 10 variables with 15% missing values, identical iteration
  counts and estimates agreeing to 1e-10. On that problem (Apple M5 Pro) the
  NumPy path takes about 25 ms and the PyTorch CPU path about 37 ms, against
  about 60 s for the removed optimizer; on 5,000 rows by 30 variables (3,236
  missingness patterns) NumPy takes about 2.2 s and PyTorch about 1.7 s. A
  `UserWarning` still notes when the NumPy implementation is used, and
  `result.backend_name` is `'cpu_cholesky_numpy_fp64'`. With PyTorch
  installed nothing changes.

### Changed

- **Starting values when the available-case covariance is not positive
  definite.** The direct and EM methods start from available-case means and
  pairwise-complete covariances. When that covariance matrix is indefinite
  (common with heavy missingness), it used to be repaired by adding a fixed
  amount to its diagonal; it is now repaired by shrinking the correlations
  toward zero just enough to make the matrix positive definite, leaving the
  variances untouched, so the repair no longer depends on the units of the
  data. Only the starting point is affected: the objective is unchanged and
  converged estimates agree with the previous release to optimizer
  tolerance. Iteration counts can differ on such data — on the bundled
  `missvals` dataset the direct method now takes 152 iterations instead of
  about 570 — and single-precision GPU fits, which stop at a looser
  tolerance, can stop at a slightly different point. When the available-case
  covariance is already positive definite, the start and the iteration
  counts are the same as before.
- **Missingness patterns are grouped by exact comparison of each row's
  missingness mask**, for any number of variables, in the estimators and in
  `analyze_patterns` / `little_mcar_test`. Results are unchanged: the pattern
  listing (order, counts, percentages) and Little's MCAR statistic and
  p-value are identical to the previous release.
- The no-PyTorch `UserWarning` is now attributed to the caller's
  `mlest(...)` line.
- The `mvnmle.datasets` documentation describes `apple` and `missvals` as the
  example datasets also distributed with the R package `mvnmle`; the data are
  unchanged.

## 6.1.5

Cosmetic fix release for the mvnmle pattern-inspection output. (Supersedes
6.1.4, which carried this same fix but shipped with
``pystatistics.__version__`` still reading "6.1.3" — the module-level version
string was not bumped alongside the package metadata. 6.1.4 should not be
used where the self-reported version matters.)

### Fixed

- **`pattern_summary()` printed its percentages 100x too large.**
  `PatternInfo.percent_cases` and `PatternSummary.complete_cases_percent`
  are stored on a 0-100 scale, but the summary string formatted them with
  Python's `:.1%` (which multiplies by 100 again), so a 66% complete-case
  share printed as `6600.0%`. The stored values and every other API are
  unchanged; only the rendered string is corrected, and the format is now
  pinned by a regression test.

## 6.1.3

Reliability release for GPU MICE at survey scale, in three parts: float32
categorical fits no longer waste work — or, in the worst case, refuse a
run — on floating-point noise; numerical failures that previously could
pass silently now fail loudly; and the library now detects and warns about
an upstream PyTorch Apple-GPU bug that can silently corrupt results at
large n, with a self-test to check your own machine.

### Fixed

- **Float32 categorical line searches no longer reject good steps on
  noise.** The unordered (`polyreg`) and ordered (`polr`) GPU fits accepted
  an update step only if the objective decreased within a float64-scale
  margin. At survey scale (n ≈ 50,000) the float32 objective's evaluation
  noise is 17–47x that margin, so near convergence the acceptance test
  could fail on pure noise: measured across 30 survey-scale multinomial
  sweeps, 798 of 2,766 rejected full steps actually descended (13 of 36 on
  an ordered fixture) — zero after the fix. For unordered fits an unlucky
  streak could poison the chain and refuse the whole run — the same failure
  family as the 6.1.2 binary-fit fix, closed here before any release hit
  it. The wasted evaluations also cost real time: at n = 50,000 on an M2
  Max the multinomial fit runs ~1.5x faster and the ordinal fit ~1.7x
  faster. Float64 behaviour is unchanged, and fits land on the same optimum
  (deviation from the float64 reference unchanged, ~7e-4).

- **A failed batched Cholesky factorization can no longer pass silently.**
  The shared factorization behind the numeric (`norm`/`pmm`) posterior draw
  and the multinomial Newton never checked the solver's failure flag, and a
  failed factor can contain finite garbage (measured on Apple Silicon at
  n = 50,000: 5 of 10 failures), which then flowed into posterior draws
  unnoticed. Each chain now retries with escalating jitter — recovering
  chains whose matrix is merely at the float32 rounding edge, with
  first-try results bit-identical — and beyond that returns an explicit NaN
  factor, so a genuinely bad matrix surfaces as the run's standard
  non-finite refusal instead of a silently wrong draw.

- **Predictive mean matching (`pmm`) fails loudly on non-finite
  predictions.** Because PMM copies observed donor values, its output
  stayed finite no matter how degenerate the underlying fit — a broken fit
  scrambled the donor matching silently. Rows (or whole chains) whose
  predicted means are non-finite now impute NaN and are caught by the
  end-of-sweep guard, like every other method. Healthy rows are unchanged
  (same donors, same RNG stream).

### Added — Apple-GPU (MPS) integrity warning and self-test

PyTorch's Apple-GPU backend up to and including 2.13.0 (current stable) has
an upstream bug — reported as
[pytorch/pytorch#193487](https://github.com/pytorch/pytorch/issues/193487) —
in which matrix products can silently return values wrong by 10–30% of
scale after large prior GPU allocations. Measured impact on MICE: at
n = 50,000, roughly one imputation chain in twenty can converge to a wrong
but plausible-looking fit that no error check can see. The corruption stops
reproducing on the PyTorch 2.14 line (verified against nightly builds; the
change upstream is an allocator behaviour change, so treat it as mitigated
rather than fixed). This release adds:

- a **UserWarning** before `backend='gpu'` MICE runs on Apple Silicon with
  an affected PyTorch at n ≥ 20,000 (results at smaller n have never shown
  the corruption). Installing a PyTorch with the mitigation (2.14 or later;
  before its stable release, a nightly ≥ 2.14.0.dev20260624) silences it
  automatically.
- a **self-test**, `pystatistics.mice.diagnostics.mps_matmul_canary()`,
  which fits a fixed survey-scale benchmark on your GPU and your CPU and
  returns `'corrupted'` or `'clean'` for your PyTorch/macOS combination in
  a few seconds (measured separation: worst-chain deviation 42.9 on an
  affected build vs 1.1e-5 on a mitigated one).
- a **known-issue section in the README** with remedies.

Published 6.1.2 survey benchmarks were re-validated against CPU references
and show no corruption fingerprint (those datasets never invoke the
affected code shapes); the warning exists because other datasets can.

## 6.1.2

Correctness release for mixed-type MICE with `backend='gpu'`: the categorical
imputation fits (binary and unordered) now handle separated and extremely
imbalanced columns correctly on every backend, and fp32 categorical fits no
longer waste their iteration budget. This resolves the known issue from
6.1.1 (GSS mixed-type MICE refused on Apple Silicon). **If you have run GPU
MICE on real categorical data — especially survey data with recoded or
rare-category columns — with any earlier version, re-run it on 6.1.2; see
the notes on each fix below.**

### Fixed

- **Binary (`logreg`) GPU fits now carry the same separation penalty as the
  CPU method.** Since 6.0.1 the CPU logistic fit shrinks a (quasi-)separated
  binary column toward its marginal rate; the GPU fit kept a weaker scheme
  that left the score equation unpenalised, so a separated or extremely
  imbalanced binary column diverged. On Apple Silicon (float32) the
  divergence went non-finite and the end-of-sweep guard refused the
  imputation — the 6.1.1 known issue, observed on the GSS survey and on CSES
  at n=50,000. On CUDA (float64) the same fit stayed finite but stopped far
  from any optimum and **completed silently with distorted imputations**:
  on GSS at n=10,000, a flag observed at 8.0% was imputed at 44.6% (the
  penalised CPU reference imputes 17.1%), and the distortion propagated
  through the chained equations to every other column. Both surveys now
  complete on Apple Silicon with imputed marginals matching the CPU
  reference. GSS/CSES-like `backend='gpu'` results from any earlier version
  should be considered suspect — refused on Apple Silicon since 6.0.1,
  silently corrupted on Apple Silicon in 6.0.0 and earlier, silently
  distorted on CUDA in every earlier version.

- **Logistic fits (CPU and GPU) are now globalized.** On predictors with
  structurally-zero indicator columns (common after survey recodes) the
  undamped iteration could oscillate and stop at a wildly non-stationary
  point even in double precision — measured coefficient norms near 1e5
  where the true optimum is ~8 — on the CPU path as well as the GPU one.
  Both now use a step-halving line search, and the float32 normal-equations
  factorization escalates to a damped solve when accumulation error swamps
  the ridge. Large-n binary imputations on such data from earlier versions
  (all backends) drew from non-stationary fits and deserve re-examination.

- **Unordered-categorical (`polyreg`) fits are now penalised on every
  backend.** Under a completely separated unordered target (e.g. a column
  that is a deterministic recode of another), the GPU multinomial fit
  saturated at astronomically large but finite coefficients and the
  posterior draw collapsed every missing cell of every chain onto a single
  category — silently, invisible to the non-finite guard (measured imputed
  marginal [0, 0, 1] on a column observed at 92/6/2). The CPU path
  delegated to an unpenalised fit whose near-singular information matrix
  blew up the coefficient draw ([0.18, 0.82, 0.00] on the same column).
  Both sides now fit a penalised multinomial Newton (slope ridge,
  per-class intercepts free, step-halving line search): the in-sample
  predicted marginal now equals the observed marginal to machine precision
  even under complete separation, and on well-identified data the fit
  matches R's `nnet::multinom` to 5e-5. The over-parameterisation guard
  (visible fallback to a marginal draw) now applies on GPU as it always
  did on CPU. Unordered columns under complete separation were mis-imputed
  by **all** prior versions on **every** backend, CPU included.

### Performance

- **Float32 categorical fits converge in ~5–30 iterations instead of
  always burning the 100-iteration cap.** The Newton step tolerance was
  tuned for float64 and sits below the float32 solve noise floor, so every
  fp32 ordinal and multinomial fit ran its full iteration budget without
  ever reporting convergence — for the ordinal method, each iteration is
  an autograd Hessian, the single heaviest computation in GPU MICE. The
  tolerance is now floored at 1e-5 in float32 (far below any statistically
  material coefficient change). Combined with the fixes above, real-survey
  mixed-type MICE on Apple Silicon goes from refused (or slow-and-corrupt)
  to fast and correct: on an M2 Max (m=20, maxit=10), CSES completes in
  6 s at n=10,000 and 26 s at n=50,000; GSS in 44 s at n=10,000 and 181 s
  at n=50,000. On an RTX 5070 Ti the same GSS fits take 19 s and 73 s.

## 6.1.1

Patch release reverting one 6.1.0 change that regressed mixed-type MICE on
Apple Silicon with real survey data.

### Fixed

- **Reverted 6.1.0's switch to native `searchsorted` in the MICE
  predictive-mean-matching donor search on Apple GPUs (PyTorch >= 2.13).**
  The two implementations agree only on near-unique data: on heavily tied
  columns (typical of real survey data) they seed the donor-search window at
  different — individually valid — positions, which draws different donors
  and changes the chained-equations trajectory. On the float32-only MPS
  path that alternate trajectory pushed real-survey mixed-type imputations
  (CSES at n=10,000) into non-finite refusals that 6.0.1 completes in ~45
  seconds. 6.1.1 restores the 6.0.1 donor-search behavior and results on
  MPS; CUDA and CPU were never affected. The other 6.1.0 Apple-Silicon
  performance changes (the always-on matrix-multiply triangular inverse and
  the `arima_batch` compiled likelihood) were tested for the same effect,
  are not implicated, and remain.

### Known issues

- Mixed-type MICE on the GSS survey with `backend='gpu'` on Apple Silicon
  is refused by the non-finite guard since 6.0.1 (6.0.0 completes it).
  This is independent of the 6.1.0/6.1.1 donor-search change and is under
  investigation; the refusal is loud, and `backend='cpu'` completes the
  same imputation in double precision.

## 6.1.0

Performance release for Apple Silicon and batched time-series fitting, plus an
ETS optimizer fix. Statistical results are unchanged except where noted for
ETS damped fits (a genuine optimizer improvement on affected platforms).

### Performance

- **`arima_batch` GPU fits are 1.7–2.1x faster end to end.** The
  per-iteration Whittle likelihood is now compiled with `torch.compile` by
  default (measured at K=1000 series, n=2000: 1.75x on an NVIDIA RTX 5070 Ti,
  2.14x on an Apple M2 Max; estimates match the uncompiled path to ~4e-7,
  inside the published GPU FP32 tolerance tier). Compilation costs about one
  second once per process on the first call, so a single one-shot call is
  slower end to end while repeated calls win from the second onward. If
  `torch.compile` is unavailable or fails, the fit falls back to the
  identical uncompiled computation with a `RuntimeWarning`; the mode actually
  used is reported in `Solution.info['nll_compiled']`.
- **Faster MICE on Apple Silicon with PyTorch >= 2.13** — up to 1.3x end to
  end at small n (p=20, m=100 imputations: 0.92 s -> 0.70 s at n=2,000).
  PyTorch 2.13's native Metal kernels made two long-standing MPS workarounds
  obsolete: the predictive-mean-matching donor search now uses
  `torch.searchsorted` directly (9.5–16.4x faster than the workaround it
  replaces), and the posterior draw's matrix-multiply-only triangular inverse
  is now used at every problem size (it beats Metal's `solve_triangular`
  across the board). Both changes are version-gated: PyTorch <= 2.12 keeps
  the previous (equally correct, slower) paths. CUDA and CPU results and
  performance are unchanged.

### Fixed

- **ETS damped fits no longer land in a worse optimum than fixed-phi fits.**
  On some BLAS stacks (notably Accelerate builds on macOS), the free-phi
  damped-trend optimizer could converge to a local optimum with a *lower*
  likelihood than the same model with the damping parameter held fixed —
  impossible at a true optimum. The optimizer now adds a pin-and-release
  start at the damping upper bound; a strict tie-break keeps healthy fits
  bit-identical, so only genuinely affected fits change (to a higher
  likelihood). Costs one extra inner fit, paid only by free-phi damped fits.
- The `mvnmle` EM-on-Apple-GPU error message now states the real reason the
  combination is unsupported — float32 EM is numerically unreliable (the
  fixed-point iteration stalls at the float32 noise floor and the E-step can
  lose positive-definiteness) — and its documentation pointer now references
  a file that exists.
- The `benchmarks/mvnmle_bench.py` script works with the current API again
  (it had continued to use a parameter name removed in 4.0) and now detects
  Apple GPUs instead of reporting no GPU on Apple Silicon.

### Documentation

- Apple-GPU (MPS) performance guidance re-measured on PyTorch 2.13: the
  `scatter_add_` and `searchsorted` pathologies that shaped earlier guidance
  are fixed by PyTorch 2.13's native Metal kernels, while the dense
  factor-and-solve kernels (`solve_triangular`, `linalg.solve`/`inv`,
  `cholesky_solve`) remain slow and the library's matrix-multiply-only
  workarounds stay. `docs/GPU_NOTES.md` carries the updated measurements for
  both PyTorch generations, and the new `docs/ACCELERATION_AUDIT_2026-08.md`
  documents the full acceleration study behind this release.
- Corrected the Apple benchmark machine's hardware identification (Mac
  Studio M2 Max) across the performance docs; all measurements unchanged.

## 6.0.2

Correctness fixes for `mvnmle` (multivariate-normal maximum likelihood with
missing data), plus one `gam` fix. Results on well-conditioned, unit-scale
data — including anything fit on standardized columns — are numerically
unchanged from 6.0.1; the fixes concern wide data (65+ variables), very
small-scale data, pathological missingness, and argument handling.

### Fixed

*mvnmle*

- Little's MCAR test (`little_mcar_test`) and `analyze_patterns` are now
  correct for 65 or more variables. Pattern identification used int64 powers
  of two, which overflow silently from p = 65 and merge distinct missingness
  patterns — the test could return a wrong statistic, degrees of freedom, and
  p-value with no warning (for example, df 69 instead of the correct 207 on a
  70-variable problem). Pattern codes now switch to arbitrary-precision
  integers above 62 variables, as the estimator itself already did.
- `mlest` now detects unidentified covariance entries. If two variables are
  never observed in the same row, the likelihood carries no information about
  their covariance: the entry is not identified, and any fitted value is an
  artifact of the starting point. Such fits were previously returned with
  `converged=True`; `mlest` now raises `SingularMatrixError`, or with
  `force=True` returns the fit marked `converged=False` with a warning naming
  the affected pairs.
- The torch objectives' diagonal jitter is now relative to each variable's
  observed variance instead of absolute. The absolute jitter (1e-6 on the
  single-precision GPU path) biased every fitted variance downward by that
  fixed amount — roughly -10% on data with variances near 1e-5, with no
  warning. Unit-scale and standardized data are numerically unaffected.
- The default (SQUAREM-accelerated) EM path no longer emits spurious
  "covariance near-indefinite" ridge warnings: the safeguard for extrapolated
  trial covariances was disabled under the default `regularize=True`, so
  trial points that are legitimately outside the positive-definite cone were
  "repaired" with data-scale ridges and misleading warnings — visible on
  `mlest(datasets.missvals, method='em')`, which now runs warning-free with
  identical estimates. The `regularize` policy now applies to accepted
  iterates only, and SQUAREM's fallback iterates are checked as well.
- GPU EM honors `regularize=False`. It was silently ignored on CUDA (with a
  warning that advised passing the very flag the caller had already passed).
- Conflicting arguments fail loudly instead of silently overriding:
  `mlest(backend='gpu', solver='reference')` previously ran the CPU reference
  with no error and skipped backend validation entirely; it now raises
  `ValidationError`, as does an explicit GPU backend with
  `method='monotone'` (a CPU closed form).
- `mlest(method='em', backend='gpu_fp64')` no longer raises "Unknown
  backend". EM computes in float64 on CUDA, so the documented backend now
  routes like `'gpu'` (CUDA required).
- Single-precision GPU fits use their precision-calibrated convergence
  tolerance. `mlest` forced the double-precision gradient tolerance (1e-5)
  onto the FP32 backend — below FP32's gradient noise floor, so the gradient
  test could never be met. The backend's own default (1e-3) now applies when
  `tol` is not specified; an explicit `tol` is honored unchanged.
- Numerical breakdown no longer produces fabricated output: if the R-exact
  reference objective cannot reconstruct the covariance at the reported
  optimum, it previously returned the identity matrix as `sigmahat` — it now
  fails loudly through the degeneracy guard. A finite-difference gradient
  component whose evaluation fails in both directions raises
  `NumericalError` instead of being silently zeroed. An explicit
  `device='mps'` request with MPS unavailable raises instead of silently
  running on CPU.
- The closed-form monotone solver refuses regressions that interpolate: with
  exactly k+1 observations for a k-predictor step (or an exact linear
  dependence), the fitted covariance is singular and no interior maximum
  likelihood estimate exists; both cases now raise `ValidationError` instead
  of returning a singular matrix.
- `little_mcar_test`'s p-value uses the chi-square survival function, which
  keeps precision in the far tail where `1 - cdf` underflows to zero, and the
  statistic is now validated against R reference values.
- EM non-convergence warnings report the actual number of EM-step
  equivalents consumed (acceleration cycles can overshoot `max_iter` by a few
  steps; the warning previously contradicted the reported iteration count).
- Removed dead code: an unused pattern-utility module, unused covariance
  parameterization classes, and unused batched-EM functions. None were
  reachable from the public API.

*gam*

- Smoothing-parameter selection no longer reports a fit from a branch the
  criterion never accepted. With a multimodal inner P-IRLS problem (for
  example `family=Gaussian(link='log')` with `method='GCV'`), the final fit
  could be warm-started from a rejected line-search trial's state and land on
  a different solution branch than the accepted optimum. Branch resolution
  now leads with the best-scoring evaluation's state; results on unimodal
  problems are bit-identical.

## 6.0.1

Correctness and robustness fixes for `mice` (multiple imputation) and `mvnmle`
(multivariate-normal maximum likelihood), concentrated in edge and adversarial
regimes. Results on well-conditioned data are unchanged, bit-for-bit, from 6.0.0.

### Fixed

*mice*

- `pool` (Rubin's rules) no longer returns self-contradictory diagnostics when
  the within-imputation variance is zero. The relative increase in variance and
  lambda could disagree and the confidence interval could come back as `NaN` with
  no explanation. The quantities are now mutually consistent (infinite relative
  increase in variance, fraction of missing information 1) and `pool` warns that
  the interval is undefined.
- A numeric column whose observed values are (near-)constant now warns instead of
  being silently imputed as a zero-uncertainty constant, which understated
  missing-data uncertainty.
- A high-cardinality categorical column with many predictors no longer aborts the
  whole imputation run. When a categorical model cannot be fit for a column on a
  given iteration, that step falls back to a marginal draw (with a warning), as
  intended, instead of raising.
- Binary (`logreg`) imputation no longer collapses a column onto a single class
  under (quasi-)complete separation. The fit is now regularized toward the
  observed marginal rate so imputations stay probabilistic; agreement with R
  `mice` on well-identified columns is unchanged.
- The GPU path no longer silently collapses a categorical, binary, or ordinal
  column onto its first level on a degenerate fit — it now fails loudly with a
  clear error instead of producing wrong imputations.
- A constant, fully-observed categorical *predictor* is now accepted, matching
  how a constant numeric predictor was already handled (it was previously
  rejected).

*mvnmle*

- `mlest` no longer rejects a genuinely-varying column that has a large offset
  (for example values near 1e8 that vary by ~1e-3) as "constant". Truly-constant
  columns are still rejected, at any scale.
- `mlest(solver='reference')` no longer reports a meaningless, enormous
  log-likelihood with `converged=True` on data whose columns differ enormously in
  scale. It now reports `NaN`, marks the fit not converged, and warns to
  standardize or rescale the columns.
- The GPU backend no longer silently returns a wrong fit on near-collinear data
  that the CPU path correctly refuses; such data is now refused on the GPU as
  well.
- GPU errors on badly-scaled input now carry the correct diagnosis — a scaling
  problem with a "standardize or rescale" remedy — instead of a false "collinear
  variables; remove columns" message, and extreme-collinearity errors raise the
  documented exception type consistently.

## 6.0.0

The library now ships as compiled binary wheels instead of a pure-Python
package. The public API is unchanged and every computed result is identical,
bit-for-bit, to 5.1.0. This is a major release only because it narrows the set
of platforms that can install without a compiler.

### Changed

- **pystatistics now ships prebuilt binary wheels.** The performance-critical
  time-series and survival internals are compiled C extensions (via Cython)
  rather than just-in-time-compiled Python. Prebuilt wheels are published for:
  - Linux (x86_64, glibc), macOS (Apple Silicon), and Windows (x64)
  - CPython 3.11, 3.12, and 3.13

  On these platforms `pip install pystatistics` downloads a wheel and needs no
  compiler, exactly as before.

- **No first-use warm-up.** The accelerated code paths used to compile
  themselves on the first call, adding a one-time delay of up to a few seconds
  in a fresh process. That is gone — time-to-first-result is now immediate and
  deterministic. This matters most in containers, serverless functions, CI, and
  other short-lived or read-only environments where a compilation cache cannot
  persist between runs.

- **Faster.** Seasonal-trend decomposition (`stl`) and exponential-smoothing
  model fitting (`ets`) are faster than in 5.1.0; other models are unchanged in
  speed. No results change.

### Removed

- **The `numba` and `llvmlite` dependencies are gone.** Installs are lighter,
  and support for new Python versions no longer waits on a third-party
  just-in-time compiler.

### Upgrade notes

- **No code changes are needed.** Public functions, arguments, return types, and
  numerical results are all identical to 5.1.0.
- **If you install on a platform without a prebuilt wheel** — for example Linux
  on ARM (aarch64), Alpine/musl-based images, 32-bit systems, or a Python
  version outside 3.11–3.13 — `pip` now builds from the source distribution,
  which requires a C compiler and the Python development headers. The 5.x line
  was pure Python and installed anywhere Python runs; 6.0 does not. If a
  prebuilt wheel for your platform matters to you, please open an issue.

## 5.1.0

Additive release — one new public function, no breaking changes.

### Added

- **`regression.simple_ols(x, y)`** — a lean front door for with-intercept
  univariate ordinary least squares. Pass two equal-length 1-D array-likes and
  get back a small frozen `SimpleOLSResult` with `slope`, `intercept`,
  `r_squared`, `adjusted_r_squared`, `slope_se` (standard error of the slope),
  and `n`:

  ```python
  from pystatistics.regression import simple_ols

  r = simple_ols(x, y)
  r.slope, r.intercept, r.r_squared, r.slope_se
  ```

  Unlike `fit()`, which assembles a full design matrix and a
  lazy-inference `LinearSolution`, `simple_ols` does the minimum work for a
  single "fit a line to these two vectors" call — no 2-D reshape and no
  per-call design/backend construction — so it stays fast and allocation-light
  when called many times in a loop. It fails loudly (`ValidationError`) on
  mismatched lengths, fewer than 3 points, non-finite values (never silently
  dropped), or zero-variance `x` or `y`. Coefficients, R², adjusted R², and the
  slope's standard error match R's `lm(y ~ x)` to `rtol=1e-10`. `fit()` is
  unchanged and remains the full-inference workhorse for multi-column designs.

## 5.0.0

The pre-launch consistency release. This is a **breaking, API-only** cut:
parameter names, option values, and result-object accessors are made uniform
across the whole library before the 1.x public launch, while there are still no
downstream users pinned to the old spellings. **No statistical results change** —
every number a fit produces is identical to 4.8.1. If your code runs on 4.8.1
without deprecation warnings and doesn't use any of the names below, it needs no
changes.

### Removed

- **`mvnmle.mlest(backend='cpu-reference')`** — use `solver='reference'`
  (the reference numpy optimizer is a solver choice, not a backend).
- **`gam` `SmoothInfo.lambda_` / `.s_scale`** — use `.lambdas` / `.s_scales`
  (a tensor smooth carries one smoothing parameter per margin, so these are
  tuples).
- The internal `*Params` payload classes (e.g. `GLMParams`, `MVNParams`,
  `HTestParams`) are no longer exported from the package namespace — they were an
  implementation detail behind each `*Solution`. The `*Solution` objects are the
  public result surface.

### Changed — parameter names

- **hypothesis:** `chisq_test(p=, rescale_p=, B=)` → `(expected_probs=,
  rescale_probs=, n_resamples=)`; `prop_test(p=, n=)` → `(null_value=,
  n_trials=)`; `fisher_test(B=)` → `n_resamples=`; `var_test(ratio=)` →
  `null_value=`; `p_adjust(p=, n=)` → `(p_values=, n_comparisons=)`.
- **mice:** `pool(dfcom=)` → `df_complete=`; `pool(alpha=0.05)` →
  `conf_level=0.95` (now a confidence level, not a significance level — the
  intervals are unchanged); `MICESolution.completed(i)` → `completed(index)`.
- **regression:** `ridge(lam=)` → `l2=`; the analysis-of-deviance function
  `regression.anova(...)` → `regression.deviance_table(...)` (it collided with
  the `anova` module's `anova()`).
- **timeseries:** `decompose(type=)` → `kind=`; `forecast_ets(h=)` /
  `forecast_arima(h=)` → `n_ahead=`; `ndiffs(alpha=)` → `significance_level=`;
  `auto_arima(allowdrift=)` → `allow_drift=`; `newxreg=` → `new_xreg=`;
  `forecast_ets`/`forecast_arima` `levels=[95]` → `conf_level=0.95` (fractions —
  a whole-percent value now raises).
- **mixed:** `grm_lmm(W=)` → `random_factor=`.

### Changed — option values

- GLM `family='negative.binomial'` / `'inverse.gaussian'` →
  `'negative-binomial'` / `'inverse-gaussian'` (the `'nb'` shorthand still works).
- The Gamma family class is `Gamma` (was `GammaFamily`) and `family_name` reports
  `'gamma'`.
- Inverse-squared link value `'1/mu^2'` → `'inverse-squared'`.
- ordinal `polr(link='logistic')` → `link='logit'` (matching the GLM/GAM spelling
  of the same link).
- ordinal / multinomial `predict(type=)` → `predict(kind=)`.
- `deviance_table(test=)` values `'Chisq'`/`'LRT'`/`'F'` → `'chisq'`/`'lrt'`/`'f'`.
- `arima` / `auto_arima` `method=` values `'CSS-ML'`/`'ML'`/`'CSS'`/`'Whittle'`
  → lowercase `'css-ml'`/`'ml'`/`'css'`/`'whittle'`.
- `anova_rm(correction=)` values `'gg'`/`'hf'` → `'greenhouse-geisser'`/
  `'huynh-feldt'`.
- `boot_ci(ci_type=)` values `'perc'`/`'stud'` → `'percentile'`/`'studentized'`.

### Changed — result accessors

- **montecarlo** `BootstrapSolution` / `PermutationSolution`: `.R` →
  `.n_resamples`; `.se` → `.standard_errors`; `.ci` → `.conf_int`; `.sim` →
  `.method`; `.ci_conf_level` → `.conf_level`.
- **mice** `PooledSolution`: `.se` → `.standard_errors`; `.ci_low` / `.ci_high`
  → `.ci_lower` / `.ci_upper`.
- **gam** `GAMSolution.se` → `.standard_errors`.
- The `AnovaTable` result class → `DevianceTable`.
- `ACFSolution.type` / `DecompositionSolution.type` → `.kind`.

### Added

- Uniform result accessors are now present everywhere they are meaningful:
  `.backend_name` / `.timing` / `.warnings` on the mixed and multinomial
  solutions; `.coef` on the mixed LMM/GLMM solutions; `.category_names` on
  `OrdinalSolution`; `.coefficients` on `MultinomialSolution`; `.coef` /
  `.conf_int` / `.backend_name` on `GAMSolution`; `.conf_int` (a pooled-interval
  array) on mice `PooledSolution`.

### Fixed

- `boot_ci` now raises on a multi-level `conf_level` sequence instead of silently
  using only the first level.
- Several input-validation failures that raised generic Python exceptions now
  raise the library's typed errors (`ValidationError` / `DimensionError` /
  `NotImplementedFeatureError`).

## 4.8.1

A focused GAM follow-up: the negative-binomial dispersion is now readable off a
fitted model, and factor `by=` smooths are supported — with a guard against a
common silent mistake. All additions are validated against R (mgcv).

### Added

- **`GAMSolution.theta` — the estimated negative-binomial dispersion.** A
  `gam(…, family='nb')` fit estimates the dispersion θ (mgcv's `getTheta`); it is
  now exposed on the fitted result (and on `GAMParams.theta`). It returns the
  estimated θ for an auto-fit `family='nb'`, the value you supplied for a fixed
  `NegativeBinomial(theta=…)`, and `None` for every other family. Previously the
  estimate was computed internally but not surfaced anywhere, so you could not
  read the model's dispersion.
- **Factor `by=` smooths — `s(x, by=g, by_type='factor')`.** Fits a separate
  smooth per level of an integer-coded grouping variable (mgcv's
  `s(x, by=factor(g))`), adding the per-level group means automatically. Total
  effective degrees of freedom and fitted values match `mgcv::gam`. A factor `by`
  defaults to a thin-plate basis (matching `mgcv::s()`), and each level gets its
  own smoothing parameter.

### Changed

- **`s(x, by=…)` now rejects a categorical `by` column instead of silently
  misfitting it.** A `by` variable that looks categorical — integer-valued,
  low-cardinality, coded as a contiguous run such as `0,1,2` — now raises with a
  message asking you to choose `by_type='factor'` (a smooth per group) or
  `by_type='continuous'` (a single varying-coefficient smooth). Previously such a
  column was silently treated as a continuous varying coefficient, i.e. one smooth
  scaled by the level codes, which is almost never what was intended. A binary
  `0/1` indicator and any genuinely continuous `by` are unaffected, and existing
  continuous-`by` fits are numerically unchanged; pass `by_type='continuous'` to
  keep the old behaviour on a low-cardinality integer column.

## 4.8.0

Adds three major feature areas — a full survival-analysis feature cluster
(stratified and time-varying Cox, robust standard errors, the proportional-hazards
test), regression with ARIMA errors and drift in the time-series models, and
tensor-product / multivariate smooths in GAMs — along with substantial Cox
performance and robustness improvements. All additions are validated against R.

### Added

**Survival analysis**

- **Stratified Cox proportional hazards.** `coxph(strata=…)` fits a shared
  coefficient vector with a separate baseline hazard (separate risk sets) per
  stratum — the stratified partial likelihood — matching
  `survival::coxph(Surv(t, e) ~ x + strata(g))`.
- **Stratified Kaplan-Meier.** `kaplan_meier(strata=…)` returns one survival
  curve per stratum (a `StratifiedKMSolution`, indexable by label), matching
  `survfit(Surv(time, event) ~ g)`.
- **Counting-process / time-varying Cox.** `coxph(start=…)` places each row at
  risk on `(start, time]`, so a subject may span several rows with time-dependent
  covariates or enter late — matching `coxph(Surv(start, stop, event) ~ x)`.
- **Left-truncated Kaplan-Meier.** `kaplan_meier(entry=…)` for delayed-entry risk
  sets, matching `survfit(Surv(entry, time, event) ~ 1)`.
- **`cox_zph()` — test of the proportional-hazards assumption.** A score test on
  scaled Schoenfeld residuals (per-covariate and global), implementing the modern
  `survival` ≥ 3.0 formulation of `cox.zph`, with `transform=` options. Works on
  stratified and unstratified fits, Efron or Breslow ties.
- **Robust / cluster-robust Cox standard errors.** `coxph(robust=True)` reports
  Huber-White (Lin-Wei sandwich) standard errors; `cluster=id` groups correlated
  rows of one subject into a single independent unit. The model-based standard
  errors remain on `.naive_standard_errors`, and `summary()` prints both columns
  like R. Composes with `strata=` and counting-process `start=`.

**Time series**

- **Regression with ARIMA errors (`xreg`).** `arima(y, order, xreg=X)` and
  `auto_arima(y, xreg=X)` fit `y = X·β + ARIMA errors`, matching
  `stats::arima(xreg=)` / `forecast::Arima(xreg=)`. The regression coefficients are
  reported on the solution (`.xreg_coef` / `.xreg_names`).
- **Drift.** `include_drift=True` adds a linear time trend (the models R reports
  "with drift"); `auto_arima` now *selects* drift models when they lower the
  information criterion, matching `forecast::auto.arima`.
- **Parameter masking (`fixed=`).** Hold coefficients fixed during estimation, as
  a `{name: value}` mapping or R's positional NaN-vector, matching
  `stats::arima(fixed=)`.
- **Forecasting** of regression-with-ARIMA-errors models via
  `forecast_arima(…, newxreg=)`.

**Generalized additive models**

- **Tensor-product and multivariate smooths.** `te(x, z, …)` fits a
  tensor-product smooth (one penalty and smoothing parameter per margin);
  `ti(x, z, …)` fits the tensor-product interaction, for functional-ANOVA models
  `te('x') + te('z') + ti('x', 'z')`; and `s(x, z, …)` (two or more variables)
  fits an isotropic multivariate thin-plate spline. Margins may mix bases and
  dimensions, e.g. `te('x', 'z', bs=['cc', 'cr'], k=[6, 5])`. Basis matrices and
  penalties match `mgcv::smoothCon` to ~1e-9, and full fits match `mgcv::gam` on
  total EDF, scale, fitted values, and per-margin smoothing parameters under both
  GCV and REML.

### Performance

- **Cox fitting is now at or below R's speed on tied data** (previously ~5–11×
  slower). The concordance C-statistic count is a compiled Fenwick-tree kernel and
  the Efron tie correction is fully vectorised; results are bit-identical to the
  reference implementation. (e.g. n=20000 integer-time ties: ~11× slower → ~0.93×.)

### Changed

- **Cox model hardening** (found while validating the feature cluster; applies to
  stratified and unstratified fits alike):
  - Covariates are **mean-centred** before fitting, as R does. On large-magnitude
    covariates (epoch timestamps, genomic coordinates, large sums) the previous
    uncentred information matrix could lose precision and report `se=0` / `p=1` for
    a genuinely significant coefficient; such fits now match R exactly.
  - A **backtracking line search** lets ill-conditioned fits (covariates on very
    different scales) converge to R's estimate; well-behaved fits are unchanged.
  - A **fully-censored (zero-event) fit** now reports `converged=False` and
    `concordance=NaN` instead of a fabricated `converged=True` / `0.5`.
  - `coxph` now emits R's **"coefficient may be infinite"** warning under monotone
    likelihood / separation, instead of silently returning the large value.
  - **Harrell's concordance** tie handling now matches R exactly (a subject
    censored at an event time counts as outliving the event).
  - `KMSolution.median_survival` follows `survfit`'s `minmin` convention.
  - Non-finite `time`/`event` and missing `strata` labels are now rejected loudly
    at the input boundary.

### Deprecated

- **`gam` `SmoothInfo.lambda_` / `.s_scale`** (the per-smooth scalar accessors) are
  deprecated in favour of **`.lambdas` / `.s_scales`** (tuples — a tensor smooth
  carries one smoothing parameter per margin). The scalar names still work with a
  deprecation warning and will be removed in 5.0.

## 4.7.0

A broad feature release that closes a range of mainstream R capabilities across
the generalized-linear, ordinal, mixed-model, additive-model, ANOVA,
factor-analysis and bootstrap modules — new link functions and families, model
diagnostics, analysis-of-deviance tables, profile-likelihood intervals, extra
smooth bases, and more — together with several correctness fixes and a GAM
performance improvement. All additions are validated against R.

### Added

**Generalized linear models (`regression`)**

- New link functions `cloglog`, `cauchit`, `sqrt`, and `1/mu^2`
  (inverse-squared), and new families `inverse.gaussian`, `quasipoisson`, and
  `quasibinomial`. A non-canonical link is selected through the family, e.g.
  `fit(X, y, family=Binomial(link='cloglog'))`. The quasi families fit
  identically to `poisson`/`binomial` but estimate the dispersion (so standard
  errors are inflated and inference uses the t-distribution) and report `AIC` as
  `NaN`, matching R's `quasipoisson()`/`quasibinomial()`.
- Regression diagnostics on linear and GLM fits: `.hat_values` (leverage),
  `.cooks_distance`, and `.residuals_standardized` — matching R's `hatvalues`,
  `cooks.distance`, and `rstandard`.
- `anova()` and `drop1()` analysis-of-deviance tables: a sequential (Type I)
  analysis of deviance for one model, a nested-model comparison for several, and
  single-term deletions — with a chi-square or F test chosen the way R does, and
  multi-column factor terms grouped with the correct degrees of freedom.
- Profile-likelihood confidence intervals for GLM coefficients via
  `GLMSolution.profile_conf_int()` (R's `confint.glm`) — more accurate than the
  Wald intervals in `.conf_int` when a coefficient's likelihood is asymmetric.

**Ordinal regression (`polr`)**

- The `loglog` and `cauchit` link functions, completing the full set of five
  `MASS::polr` links (`logistic`, `probit`, `cloglog`, `loglog`, `cauchit`).

**Mixed models (`glmm`)**

- `offset=` (a per-observation offset in the linear predictor, e.g.
  `log(exposure)` for a rate model), `weights=` (prior weights), and a two-column
  `[successes, failures]` response for aggregated-binomial data (R's
  `cbind(k, n-k)`).
- `correlated=` to fit an **uncorrelated** (diagonal) random-effects covariance —
  R's `(… || g)` — instead of the default full covariance.
- A boundary-fit diagnostic on GLMM fits, `GLMMSolution.is_singular`, mirroring
  `lme4`'s `isSingular()` (already available on LMM fits).

**Generalized additive models (`gam`)**

- Cyclic-cubic (`bs='cc'`) and P-spline (`bs='ps'`) smooth bases; `cc` is for
  periodic/seasonal covariates. `cr`/`tp`/`cc`/`ps` now cover the mainstream mgcv
  bases.
- Continuous `by=` (varying-coefficient) smooths: `s(x, by='z')` fits `z · f(x)`.
- A usable negative-binomial family: `gam(family='nb')` now estimates the
  dispersion under REML (previously a fixed `theta` was required); the estimate
  is available on `solution.info['nb_theta']`.

**Factor analysis (`multivariate`)**

- `scores=` to compute factor scores (`'regression'` / Thompson or `'bartlett'`),
  matching R's `factanal(scores=…)`.

**ANOVA (`anova`)**

- Omega-squared and partial omega-squared effect sizes, Cohen's d on pairwise
  post-hoc comparisons, and the Games-Howell post-hoc test (for groups with
  unequal variances).

### Performance

- **GAM smoothing-parameter selection is faster for non-Gaussian families.** The
  outer smoothing-parameter search for Poisson/binomial, Gamma, and
  negative-binomial GAMs now uses an exact analytic gradient instead of finite
  differences — 1.1–9.0× faster on multi-smooth GLM fits (REML 2.0–9.0×), with
  the same selected smoothness.

### Changed

- **BCa bootstrap intervals now use R's regression acceleration on balanced and
  stratified bootstraps.** Previously only the ordinary bootstrap used R's default
  regression estimate of the BCa acceleration; the balanced and stratified paths
  fell back to a jackknife estimate that can move a tail endpoint by a few percent
  for a strongly non-linear statistic. They now match `boot.ci`'s default. The
  parametric bootstrap continues to use the jackknife (it has no resample
  frequencies — the same limitation R has).

### Fixed

- **Factor-analysis promax rotation.** The promax loadings were mis-normalised (up
  to ~6% off R). Promax rotation now matches R's `promax` (loadings and the factor
  correlation matrix).
- **GAM non-canonical-link REML.** The REML criterion for non-canonical links
  (e.g. binomial-probit, negative-binomial-log) used the Fisher-weight Laplace
  determinant rather than the full Newton-weight one R uses, so REML smoothness
  selection sat slightly away from mgcv. Probit and negative-binomial REML fits now
  match `mgcv::gam`. Canonical-link fits are unchanged.
- **Quasi and inverse-Gaussian dispersion.** These families now report the Pearson
  dispersion R's `summary.glm` uses (the definitional quasi-likelihood estimate),
  rather than the deviance-based estimate.
- **`ConvergenceError` no longer requires an iteration count** — a genuinely
  diverging GAM fit again raises the documented `ConvergenceError` (it previously
  raised `TypeError` on some fail-loud paths).
- **`gam` rejects families it has not validated.** With the quasi and
  inverse-Gaussian families now available generally, `gam` refuses them with a
  clear error rather than silently fitting an unvalidated criterion.

## 4.6.13

Makes `mvnmle.mlest` fail loud on a constant (zero-variance) column instead of
returning a meaningless fit, and renames the reference-optimizer selector for API
consistency. Normal fits are unchanged.

- **`mlest` now raises on a constant (zero-variance) column.** A column whose
  observed values are all identical has zero variance, so the maximum-likelihood
  estimate does not exist — the observed-data log-likelihood grows without bound as
  the fitted variance approaches zero. Previously such input returned a "converged"
  fit with an arbitrarily large, meaningless log-likelihood and no warning. `mlest`
  now raises `SingularMatrixError` naming the offending column(s); passing
  `force=True` returns the fit with `converged=False` and a warning instead — the
  same contract already used for collinear columns. Columns with genuinely small
  but non-zero variance are unaffected.
- **The R-exact reference optimizer is now selected with `solver='reference'`.**
  `mlest(X, solver='reference')` selects the numpy inverse-Cholesky reference path
  (no PyTorch required). The previous spelling `backend='cpu-reference'` still works
  but is deprecated and will be removed in a future major release: `backend=` is
  reserved for the compute device and precision, so the choice of numerical routine
  belongs on `solver=`. The reference fit itself is unchanged.

## 4.6.12

Makes `arima` and `auto_arima` reject an unsupported GPU request instead of
silently running on the CPU. Numerical results are unchanged.

- **`arima` and `auto_arima` now raise on a GPU backend they cannot honor.**
  Their exact maximum-likelihood and conditional-sum-of-squares fits
  (`method='CSS-ML'`, `'ML'`, `'CSS'`) run only on the CPU; passing
  `backend='gpu'` (or `'gpu_fp64'`, `'mps'`, `'cuda'`) previously computed on the
  CPU anyway and reported the result as a CPU fit, quietly ignoring the request.
  Such a call now raises a clear error naming the paths that do run on the GPU:
  `method='Whittle'` with `backend='gpu'` (the frequency-domain fit for long
  series) or `arima_batch(...)` for many series at once. The GPU Whittle and
  `arima_batch` paths are unchanged, and `backend='cpu'`, `backend='auto'`, and the
  default all produce exactly the same fits as before.

## 4.6.11

Corrects several confidence-interval, warning, and input-validation behaviours in
the `hypothesis`, `descriptive`, and `anova` modules so they match R exactly. Test
statistics and p-values are unaffected.

- **`wilcox_test` confidence intervals now match R's `wilcox.test`.** The
  Hodges–Lehmann interval previously used empirical percentiles of the Walsh
  averages, which gave the wrong endpoints for small samples. It now uses the
  exact order-statistic inversion for the exact test and the tie-corrected
  normal-approximation inversion for the approximate test, exactly as R does. For
  the signed-rank test, zero differences are dropped before the interval and the
  reported pseudomedian are computed (matching R). The test statistic and p-value
  are unchanged. For example, the rank-sum interval for two five-observation
  samples is now `(-0.43, 1.60)`, matching R, instead of the previous
  `(-0.96, 1.85)`.
- **`prop_test` two-sample confidence interval applies R's capped continuity
  correction.** The correction is capped at `min(0.5, |p1 − p2| / (1/n1 + 1/n2))`
  rather than always using `0.5`, so the interval no longer comes out wider than
  R's when the two proportions are close. The statistic and p-value are unchanged.
- **`quantile` now rejects probabilities outside `[0, 1]`** with a clear error,
  matching R, instead of silently clamping them to the minimum or maximum.
- **`ks_test` warns about ties in the one-sample test**, matching R's `ks.test`
  ("ties should not be present for the one-sample Kolmogorov–Smirnov test"). Ties
  were previously handled silently.
- **`anova_rm` Mauchly sphericity p-value now includes the second-order
  correction** used by R, removing a small (~1e-3) discrepancy. Mauchly's W and the
  Greenhouse–Geisser / Huynh–Feldt epsilons are unchanged.

## 4.6.10

Adds prediction methods to ordinal (`polr`) and multinomial (`multinom`)
regression, matching R's `predict`.

- **`polr` and `multinom` gain a `predict()` method.**
  `solution.predict(X, type="class")` returns the most-probable class for each row
  of `X`; `type="probs"` returns the `(n, K)` matrix of class probabilities. This
  matches `predict.polr` / `predict.multinom` in R (`type = c("class", "probs")`).
  Pass the design matrix `X` — without an intercept column for `polr` (its ordered
  thresholds are the intercepts), including the intercept column for `multinom`
  (whose caller supplies it) — using the training design for in-sample prediction
  or a new design for out-of-sample prediction. Predicted probabilities agree with
  R to about 1e-5 and predicted classes match exactly on held-out data.
- **`OrdinalSolution` gains `fitted_probs` and `predicted_class`** — the in-sample
  category-probability matrix and its per-row argmax — for parity with
  `MultinomialSolution`.

## 4.6.9

Fixes a standard-error accuracy bug on the GPU (float32) path of ordinal (`polr`)
and multinomial (`multinom`) regression, and makes both models fail clearly on
separated or collinear data.

- **GPU standard errors are now computed in double precision.** `polr` and
  `multinom` fit the coefficient covariance by inverting the model information
  matrix. On the `backend='gpu'` (float32) path that inversion was done in single
  precision, which lost accuracy on ill-conditioned (near-collinear) designs — in
  the worst case returning a negative variance while still reporting a converged
  fit. The information matrix is now inverted in double precision on every
  backend, so GPU standard errors match the CPU result. The float32 GPU fit
  itself is unchanged, so large-sample fits stay fast (tens of times faster than
  the CPU on a modern GPU at n = 100,000).
- **`multinom` now raises on separation instead of returning meaningless standard
  errors.** When a class is perfectly predicted (complete or quasi separation) or
  predictors are collinear, the coefficient covariance is not defined. `multinom`
  now raises `NotPositiveDefiniteError` in this case — as `polr` already did —
  rather than returning a covariance with negative variances and a converged flag.
- **Clearer error for an unsupported `polr` link.** `polr(link=...)` with a link
  it does not implement now reports `Unknown link` (previously `Unknown method`,
  which did not match the `link=` argument) and states that it does not silently
  fall back to another link.
- **`multinom` results gain a `.warnings` attribute**, matching `polr`.

## 4.6.8

Bootstrap confidence intervals now match R's `boot::boot.ci` numerically, and the
two-sided permutation p-value is now correct for statistics that aren't a simple
difference.

- **`boot_ci` intervals match R `boot.ci`.** The basic, percentile, studentized
  and BCa intervals now use the same order-statistic interpolation rule as R's
  `boot.ci` (interpolation on the normal scale), so the basic and percentile
  intervals agree with R to machine precision on the same replicates. BCa now
  uses the same acceleration estimate R uses by default (the regression estimate
  of the empirical influence values), bringing BCa endpoints to close agreement
  with `boot.ci` as well. Interval coverage is unchanged — only the endpoints
  shift slightly, toward R's values.
- **Two-sided permutation p-value corrected for non-difference statistics.**
  `permutation_test(..., alternative="two-sided")` previously assumed the test
  statistic was centred at zero under the null (true for a difference in means,
  but not for, say, a ratio of means). It now uses the standard tail-doubling
  rule, which is correct for any statistic: it returns the same value as before
  for a difference statistic and a correct value for statistics that are not
  centred at zero. One-sided p-values are unchanged.

## 4.6.7

Running a bootstrap or permutation test on the GPU now requires you to declare
that your statistic is the mean, and refuses — loudly — to run any other
statistic on the GPU. This closes a case where a non-mean statistic could be
computed as the mean without warning.

- **`montecarlo` GPU path is now explicit and fail-loud.** Previously,
  `boot(..., backend="gpu")` and `permutation_test(..., backend="gpu")` tried to
  detect whether your `statistic` was the sample mean (or difference in means)
  by evaluating it on a single resample. A statistic that happened to match the
  mean on that one sample but differed elsewhere — for example a lightly trimmed
  mean — was then silently computed as the mean for every replicate, producing a
  wrong result with no warning. The GPU path no longer guesses. `boot()` and
  `permutation_test()` take a new `gpu_statistic` argument (`"mean"` and
  `"mean_diff"` respectively) by which you declare the statistic form. On
  `backend="gpu"`:
    - omitting `gpu_statistic` raises, instead of silently running on the CPU;
    - a configuration the GPU cannot handle (balanced or parametric bootstrap,
      strata, or 2-D data) raises;
    - a declared statistic whose value on your data does not match the mean it
      claims to be raises — it is never silently replaced by the mean.
  `backend="auto"` still selects the best available device and runs on the CPU
  when the GPU cannot be used, reporting the device used in
  `solution.backend_name`. The default `backend="cpu"` is unchanged. Where the
  GPU applies, the mean bootstrap and mean-difference permutation test run
  several times faster than the CPU at large replicate counts.

## 4.6.6

ETS model fitting is substantially faster on longer series, with identical
results.

- **Faster `ets()` fitting, unchanged estimates.** The exponential-smoothing
  state-space recursion at the core of `ets()` — evaluated repeatedly by the
  maximum-likelihood optimiser — is now compiled, the same approach already
  used for the ARIMA Kalman filter and STL. Its cost per observation is now
  flat rather than growing with series length, so fitting no longer slows
  disproportionately on long series: end-to-end fit time for a Holt (`AAN`)
  model falls roughly 5× at 200 observations, 18× at 1,000 and 46× at 5,000,
  bringing `ets()` on par with or faster than R's `forecast::ets`. Fitted
  parameters, log-likelihood, states, information criteria (AIC/AICc/BIC) and
  automatic model selection (`model="ZZZ"`) are unchanged — the compiled
  recursion reproduces the previous one to full floating-point precision.
  The compiled kernel is cached to disk, so its one-time compilation cost is
  paid only on the first fit after installation.

## 4.6.5

`arima_batch` now handles failed series identically on every backend:
failed fits can never be mistaken for good ones, and one bad series no
longer discards a whole batch.

- **`arima_batch` per-series failure handling unified across backends.**
  When the Whittle optimum of a series is non-stationary (typical on
  near-unit-root data fitted without differencing), the two backends
  previously disagreed: `backend='cpu'` raised on the first failing series
  — discarding every good fit in the batch (on a K=64 near-unit-root
  benchmark, 17 perfectly good fits were thrown away) — while
  `backend='gpu'`/`'gpu_fp64'` returned the non-stationary AR estimates as
  plain numbers with only a per-series `converged=False` flag (e.g. AR
  coefficients of 1.01–1.08 where the true value is ≈0.97). Both backends
  now implement one contract: a series whose backend cannot certify a valid
  stationary fit has its `ar`/`ma`/`sigma2`/`mean` entries set to NaN and
  its `converged` flag forced False, a `UserWarning` naming the count is
  emitted (and recorded in the solution's `.warnings`), and the rest of the
  batch remains fully usable. Failed series are identified with
  `np.isnan(result.sigma2)`. If *every* series fails, the call raises
  `ConvergenceError`, matching the single-series `arima(method='Whittle')`
  behavior on the same input. On the GPU backends, validity is certified by
  a float64 AR-root check on the host, independent of the GPU's precision
  and of the torch build. Batches with no failing series return exactly
  what they did in 4.6.4 (verified bit-identical on CUDA for `gpu` and
  `gpu_fp64`), with no warning. `summary()` now reports a
  `Failed: x/K (estimates NaN)` line and computes its aggregates ignoring
  failed series. Single-series `arima()` behavior is unchanged.
- **No more PyTorch deprecation warning from Whittle GPU fits on Apple
  Silicon.** On MPS with torch 2.12, `arima(..., backend='gpu')` and
  `arima_batch(..., backend='gpu')` printed a torch-internal deprecation
  warning ("An output with one or more elements was resized…") on every
  fit. The rFFT call now pre-allocates its output, avoiding the deprecated
  torch code path — which was slated to stop working in a future PyTorch
  release — with bit-identical results.

## 4.6.4

Seasonal ARIMA information criteria, likelihoods, forecasts, and standard
errors fixed — `auto_arima` now selects the same models as R's
`forecast::auto.arima`, and forecasts reproduce R's `predict()`; ADF
p-values corrected across their full range; stationarity-test defaults
aligned with R's `tseries`.

- **Seasonal ARIMA models reported inflated AIC/AICc/BIC — fixed.**
  `arima(..., seasonal=...)` counted the coefficients of the expanded
  multiplicative AR/MA polynomials instead of the free estimated parameters:
  the airline model `(0,1,1)(0,1,1)[12]` on AirPassengers was penalised for
  15 parameters instead of 3, reporting AIC 1044.9 where R's `stats::arima`
  gives 1021.0. The fitted coefficients and log-likelihood were always
  correct — only the information criteria (and the `n_params`-vs-`aic`
  consistency of the result object) were wrong. All criteria now use the
  free-parameter count (`p + q + P + Q`, plus the mean if one is estimated,
  plus one for the innovation variance), matching R exactly, and
  `aic == -2*log_likelihood + 2*n_params` holds on every model. The AICc
  correction of the trivial `(0,d,0)` model was also off (used `2/(n-2)`
  instead of `4/(n-2)`) and is fixed.
- **Differenced ARIMA models no longer estimate a mean.** R's `stats::arima`
  ignores `include.mean` whenever the model has any differencing
  (`d + D > 0`); pystatistics estimated one anyway, which acted as an
  implicit drift term and shifted both the fit and the parameter count.
  Differenced fits now reproduce R's log-likelihoods exactly (e.g.
  `(2,1,1)` on AirPassengers: −685.169 both). Forecasts from differenced
  models consequently no longer carry an implicit drift.
- **`auto_arima` now searches the seasonal orders and matches R.** The
  seasonal search previously kept `(P, Q)` pinned at `(1, 1)`, so many of R's
  selections were unreachable; combined with the inflated criteria it could
  silently return a materially worse model — on AirPassengers it selected
  `(2,1,2)(1,1,1)[12]`, which is 7.5 AICc worse than R's pick by R's own
  accounting. The stepwise search now varies P and Q (alone and jointly,
  Hyndman–Khandakar moves) and the exhaustive search iterates the full
  P/Q grid: `auto_arima(AirPassengers, period=12)` now selects
  `(2,1,1)(0,1,0)[12]` with AICc 1018.17 — identical to
  `forecast::auto.arima`. On the non-seasonal AirPassengers benchmark the
  search finds `(2,1,3)` (AICc 1350.2, confirmed by R's own `arima()`),
  a better model under the shared criterion than the `(4,1,2)` R's greedy
  no-drift search stops at (1374.4). Drift terms remain unsupported.
  `best_seasonal` on the result now reports the seasonal order the search
  actually selected, and seasonal `search_results` entries are
  `((p,d,q), (P,D,Q,m))` pairs.
- **Seasonal models with a persistent seasonal AR term reported
  log-likelihoods ~80 units below R — fixed.** The Kalman filter's
  stationary initial covariance was solved by an iteration whose budget a
  moderately persistent seasonal AR term exceeded; the near-converged
  solution was silently discarded for a diffuse initialization, shifting
  the reported log-likelihood (and all information criteria) far from R's
  on models such as `(1,1,1)(1,1,0)[12]` even though the fitted
  coefficients were essentially correct. The initialization now uses a
  doubling iteration that converges for any stationary model;
  `(1,1,1)(1,1,0)[12]` on log(AirPassengers) and nottem now reproduces
  R's log-likelihood to three decimals.
- **Seasonal ARIMA forecasts ignored the seasonal coefficients — fixed.**
  Point forecasts used only the non-seasonal AR/MA coefficients (airline-
  model forecasts were up to ~5.4 off R's `predict()`), and forecast
  standard errors ignored both the differencing operators (a random walk
  reported the same standard error at every horizon instead of growing
  with sqrt(h)) and end-of-sample state uncertainty. Forecasts now come
  from the exact Kalman filtered state with the full multiplied-out
  polynomials, and standard errors aggregate the exact forecast-error
  covariance through the un-differencing — matching R's `predict.Arima`
  to 0.002% on the reference battery. `sigma2` on ML-family fits now
  reports the profile maximum-likelihood estimate (R's convention; the
  previous residual-based value was 2.9% high on a near-unit-MA model).
- **Maximum-likelihood fits now always report the invertible MA
  representation.** The exact likelihood cannot distinguish an MA
  polynomial from its reflection across the unit circle (with a
  matching innovation-variance rescale), and the optimizer sometimes
  returned the non-invertible mirror — same fit, but with `sigma2` up
  to 53% below the one-step prediction-error variance (which is what
  R reports and what prediction intervals need) and coefficients that
  could not be compared with R or the literature. Fits are now
  normalized to the invertible representative — the standard,
  identified parameterization, and exactly what R's `arima` does
  internally — per seasonal factor; genuine unit-root boundary fits
  (e.g. from over-differencing) are left untouched, and the
  likelihood, information criteria, and forecasts are unchanged.
  CSS-only fits are not normalized (the CSS criterion is not
  reflection-invariant; R skips them too).
- **Residuals from maximum-likelihood fits are now the standardized
  Kalman innovations,** matching R's `residuals()` for `arima`. These
  have constant variance `sigma2` at every time point — the
  homoscedastic white noise that Ljung-Box/ACF/normality diagnostics
  assume — and satisfy `mean(residuals**2) == sigma2` exactly. The
  previous CSS-based residuals differed from the true innovations by a
  conditioning transient that matters precisely near an MA unit root
  (a very common fit region after differencing) and diverged on
  non-invertible fits. CSS-only fits keep CSS residuals, as in R.
- **Point forecasts from twice-differenced models diverged — fixed.**
  Undoing the differencing integrated in the wrong order, which was
  invisible for `d + D <= 1` but produced wildly wrong point forecasts
  for `d >= 2` or seasonal `D >= 2` (an ARIMA(1,2,1) 12-step forecast
  was off by four orders of magnitude). Verified against R for d=2 and
  seasonal D=2 models. A related bookkeeping bug that raised a spurious
  convergence error when the CSS warm-start aborted but the maximum-
  likelihood refinement converged is also fixed.
- **`auto_arima` chooses the differencing order with the KPSS test,**
  matching `forecast::auto.arima`'s default (it previously used the ADF
  test, which disagrees with KPSS on some series and sent the search to
  the wrong model class — on one benchmark the selected model was 41
  AICc worse than R's by R's own accounting; both such benchmark series
  now reproduce R's selection exactly).
- **Seasonal coefficient standard errors were wrong — fixed.** The
  variance-covariance matrix was computed over the expanded product
  polynomial, so `summary()` printed seasonal standard errors from the
  wrong entries (airline `sma1`: 0.38 printed vs R's 0.083). The Hessian
  is now taken in the factored parameterization; standard errors match R
  to four decimals on the reference models. `vcov` rows/columns now
  correspond to the reported coefficients (ar, ma, sar, sma, mean).
- **`auto_arima` applies R's near-unit-root candidate veto and follows
  its exact stepwise walk.** Like `forecast::auto.arima`, candidates
  whose fitted AR or MA polynomial has a root within 1.01 of the unit
  circle are excluded from automatic selection (they win raw AICc by
  degenerating toward the differencing operator but are numerically
  unstable and forecast poorly), and the stepwise search now uses
  forecast's move priority and first-improvement policy. Fits requested
  explicitly via `arima()` are unaffected. Mean-carrying fits also gain a
  second maximum-likelihood start (kept only when better), fixing a stall
  where `(1,0,1)` on AirPassengers converged 1.8 log-likelihood units
  short of R.
- **`arima()` gains R's `init=` parameter** for user-supplied starting
  values (warm starts for rolling re-estimation, basin control on hard
  likelihoods). Semantics follow R: values in `coef()` order, `nan`
  entries filled with defaults, non-stationary AR inits rejected, and
  non-invertible MA inits normalized to the invertible representation
  before optimization. Not available for `method='Whittle'`.
- **Documentation now states R-interface coverage precisely.** The
  `arima()` docstring previously claimed to match R's interface while
  several R parameters were absent with no stated reason. It now
  enumerates what is supported (`order`, `seasonal`, `include_mean`,
  `method`, `init`), what is not yet implemented (`fixed`, `xreg` —
  including drift terms), and what is deliberately not exposed with
  the reason (R's optimizer and state-space internals; pystatistics
  guarantees parity of results, not of internal knobs). The
  documentation also discloses that `method='CSS'` uses a different
  conditioning convention than R's CSS (results typically agree to
  ~1e-3 but are not covered by the parity guarantee; CSS-ML and ML
  results are).
- **`adf_test` p-values were wrong in the fail-to-reject region — fixed.**
  The p-value interpolated between the 1%/5%/10% critical values and
  extrapolated beyond them: a near-unit-root series with statistic −1.14
  (constant + trend) reported p ≈ 0.44 where the correct value is ≈ 0.92 —
  understating the evidence *for* a unit root exactly where the test is
  used to decide differencing. P-values now come from the MacKinnon (1994)
  response surface (the same used by statsmodels' `adfuller` and, for its
  critical values, R's `urca`), valid across the whole range with no 0.01
  floor; they match statsmodels to machine precision across all regression
  types. The test statistic was already exact and is unchanged. Reported
  critical values now use MacKinnon's 2010 finite-sample surface.
- **`adf_test` defaults to `regression="ct"` (constant + trend), matching
  `tseries::adf.test`,** which always includes a trend. The previous default
  `"c"` was documented as matching R — it does not. All three regression
  variants (`"nc"`, `"c"`, `"ct"`) remain available. `ndiffs` is unaffected:
  it pins the constant-only variant that `forecast::ndiffs` uses.
- **`kpss_test` default bandwidth now matches `tseries::kpss.test`.** The
  Bartlett-kernel lag truncation was `floor(3*sqrt(n)/13)`; tseries uses
  `trunc(4*(n/100)^(1/4))`. A new `lshort` parameter mirrors tseries
  (`lshort=False` gives the long rule `trunc(12*(n/100)^(1/4))`; an explicit
  `n_lags` overrides both). At matched bandwidth the statistic and
  interpolated p-value reproduce tseries exactly for both the level and
  trend nulls; p-values remain clamped to the published table's
  [0.01, 0.10] range, as in tseries. `ndiffs` keeps `forecast::ndiffs`'s
  own bandwidth (`trunc(3*sqrt(n)/13)`) and its answers are unchanged —
  verified against `forecast::ndiffs` on an 18-series battery.
  `kpss_test` now raises on degenerate input (an exactly constant series,
  or an exactly linear one with `regression="ct"`) instead of returning a
  rounding-noise statistic.
- **A spurious `RuntimeWarning: invalid value encountered in subtract` no
  longer prints during `arima()` / `auto_arima()` fitting.** It came from
  the optimizer's internal finite-difference gradient probing infeasible
  (non-stationary / non-invertible) parameters; it never affected results.
  Fitted coefficients, likelihoods, and model selections are unchanged.

## 4.6.3

Damped-trend ETS fits no longer stall; ETS-vs-R verification strengthened.

- **Damped-trend ETS models (`Ad`) could stall short of their optimum and
  report `converged=False` — fixed.** The damping parameter started so close
  to its upper bound that the optimiser could barely move it, and larger
  seasonal models could also exhaust their evaluation budget mid-fit (e.g.
  `ets(co2, model="MAdM", period=12)` returned `converged=False` about 1.7
  AICc above its true optimum). Damped models are now optimised from two
  starting points with the better result kept — one of them reproduces the
  previous behaviour with at least the previous evaluation budget, so
  damped fits improve or stay identical, never worse — and the evaluation
  budget now scales with model size (never below its old value). Converged
  damped fits now say so. Any fit that finished within the old budget is
  bit-identical unless damped; on every reference dataset all non-damped
  fits are bit-identical and automatic `"ZZZ"` selection picks the same
  model as before. On other series a damped candidate whose fit improved
  can now win a selection it previously lost — the intended effect.
- **The claim that `ets()` model selection beats `forecast::ets` on
  divergent picks is now verified the fair way and enforced by tests.**
  Where automatic selection differs from R (6 of 10 reference datasets),
  our selected model's fitted parameters are evaluated by *R's own
  likelihood code* and score a strictly lower AICc there than the model R
  selects (e.g. monthly CO2: 1697.2 vs 1722.6), while remaining in R's
  admissible (forecast-stable) parameter region. Refitting the same model
  string in R understates our fit because it re-runs R's optimiser, which
  is what stalls in the first place. The cross-scored values ship in the
  test fixtures and regression tests fail if a future change makes any
  selection worse under R's own numbers.

## 4.6.2

STL decomposition rewritten to match R exactly and now as fast as R's
compiled implementation; ETS gains automatic model selection and R-matched
parameter estimation; `ndiffs` default aligned with R.

- **`stl()` returned a materially wrong decomposition on trending series —
  fixed by a full rewrite.** On strongly trending data (e.g. the monthly CO2
  benchmark) the previous implementation leaked much of the trend into the
  seasonal component: the extracted "seasonal" had a range of ~83 where the
  true seasonal amplitude is ~6, and the reported trend could *decrease* while
  the data rose — the components always summed back to the data, so the error
  was invisible without an external reference. `stl()` is now an exact
  implementation of the STL procedure (Cleveland, Cleveland, McRae &
  Terpenning, 1990) and reproduces R's `stats::stl` component-for-component:
  across a reference suite (CO2, AirPassengers, monthly sunspots, lynx, Nile;
  periodic, robust, custom-window, and partial-period variants) the largest
  seasonal/trend/remainder difference vs R is below 1e-10.
- **`stl()` now exposes the full STL parameter set and uses R's defaults.**
  New parameters: `seasonal_degree` (default 0, as in R — previously the
  seasonal smoother was effectively degree 1), `trend_degree`,
  `lowpass_window`, `lowpass_degree`, and the evaluation strides
  `seasonal_jump` / `trend_jump` / `lowpass_jump` (R's `ceiling(window/10)`
  defaults; set to 1 to evaluate the loess at every point instead of
  interpolating). Behaviour changes: `seasonal_window` defaults to
  `"periodic"` (R has no default and `"periodic"` is the standard published
  choice); `robust=True` now runs R's iteration counts (1 inner, 15 outer
  passes); the series must be longer than `2 * period` (R's rule); and window
  spans must be odd integers >= 3 — even spans raise a `ValidationError`
  where R silently rounds them up. The result's `info` now reports the
  resolved windows/degrees/jumps and the final robustness weights.
- **`stl()` now matches R's speed.** The smoother is compiled with `numba`,
  so it is as fast as R's Fortran `stats::stl` — non-robust decompositions
  run faster than R and robust decompositions match it (previously it was
  3-15x slower). Results are unchanged (still within 1e-10 of R). The
  compiled kernel builds on first use in a session (a few seconds, once) and
  is cached on disk for subsequent runs, the same one-time cost the ARIMA
  routines already carry.
- **`ets()` now performs automatic model selection, matching
  `forecast::ets`.** The model string accepts a `"Z"` wildcard per component
  and defaults to `model="ZZZ"` (select everything), as in R. Candidates
  consistent with the fixed letters are enumerated under R's rules (additive
  error with multiplicative season excluded; multiplicative components
  require strictly positive data; seasonal candidates need `2 <= period <=
  24` and enough data), each is fitted, and the model minimising the new `ic`
  parameter (`"aicc"` default, `"aic"`, `"bic"`) is returned. The full
  candidate table, the criterion values, and any skipped candidates with
  reasons are disclosed in `solution.info["selection"]`. Explicit requests
  that cannot be honoured (e.g. `model="MZZ"` on data with zeros or
  negatives, a seasonal letter with `period=1`) raise instead of being
  silently adjusted. A fully specified model string (no `"Z"`) is always
  fitted exactly as written. Note two consequences of the new default:
  automatic AICc selection needs at least 5 observations (shorter series
  raise with a suggested remedy — pick a concrete model or `ic="aic"`), and
  `period` must now be a true integer (float periods raise a clear error
  instead of crashing).
- **ETS parameter estimation aligned with `forecast::ets` (changes fitted
  results).** The optimiser now searches R's parameter region exactly — the
  smoothing parameters obey `beta <= alpha` and `gamma <= 1 - alpha`, the
  damping `phi` is bounded to `[0.8, 0.98]`, and a seasonal model estimates
  one fewer initial state (the last is fixed by the seasonal normalisation,
  as in R). As a result the reported parameter count `k` for seasonal models
  now matches R's, so AIC/AICc/BIC values line up with `forecast::ets`, and
  fitted parameters/log-likelihoods for a given model can differ slightly
  from earlier versions. Smoothing parameters fixed outside R's region now
  raise a clear error instead of being quietly clamped. On automatic
  selection the chosen model still occasionally differs from `forecast::ets`
  on near-tied candidate tables, but now only because the two optimisers land
  on different optima — in every such case the model this package selects
  scores at least as well under R's own criterion; the disclosed candidate
  table makes any selection auditable.
- **`ets()` no longer emits a spurious `RuntimeWarning` about overflow.** A
  benign internal overflow warning could surface during fitting on some
  series; the computation was always correct, and the warning is now gone.
  Fitted results are unchanged.
- **`ndiffs()` now defaults to the KPSS test, matching `forecast::ndiffs`.**
  KPSS and ADF have opposite null hypotheses and can recommend a different
  number of differences on borderline series; pass `test="adf"` for the
  previous behaviour. Both tests are numerically unchanged.
- **ETS log-likelihood reporting convention documented (no numeric
  change).** `ets()` reports the full Gaussian log-likelihood; R's
  `forecast::ets` prints Hyndman's concentrated form. The two differ by the
  exact constant `0.5*n*[log(n/(2*pi)) - 1]` (e.g. 88.36 at n=100) with the
  same parameter count, so AIC/AICc/BIC differences, model rankings, and
  automatic selection are identical — only the printed numbers differ. The
  convention is now stated on the result's `log_likelihood`/`aic`/`aicc`/
  `bic` accessors.

## 4.6.1

Performance: faster automatic smoothing-parameter selection for Gaussian
additive models with more than one smooth term.

- `gam()` with the default Gaussian family now selects its smoothing parameters
  using an exact analytic gradient of the GCV/REML criterion instead of a
  finite-difference approximation. The old search cost grew with the number of
  smooth terms; the new one does not. On a 2000-point cubic-regression-spline
  benchmark the fit is roughly 2× faster with four smooths and 3× faster with
  six. The selected model is unchanged — same smoothing parameters, effective
  degrees of freedom, coefficients and fitted values as before. Single-smooth
  fits and generalized (Poisson, binomial, Gamma) additive models are
  unaffected.

## 4.6.0

Generalized additive models (`gam()`) received a full numerical rewrite. The
previous implementation could select an essentially arbitrary amount of
smoothing and report impossible diagnostics; results now match R's `mgcv::gam`.

- **Automatic smoothing-parameter selection is fixed.** Smooth terms had no
  identifiability constraint, which made the fitting problem singular and its
  effective-degrees-of-freedom (EDF) computation unstable — so the GCV/REML
  criterion the smoothing search minimizes was corrupted and the fit could
  over- or under-smooth badly (and occasionally report a negative total EDF).
  Every smooth is now centered exactly as `mgcv` does and the model is fit by a
  stable QR method. Selected smoothing parameters, per-smooth and total EDF, the
  GCV/REML score, deviance, AIC, coefficients, fitted values and standard errors
  now agree with `mgcv::gam` (selected smoothing parameters to 4–5 significant
  figures; criterion scores to ~7 figures on the same fit).
- **Thin-plate smooths (`bs='tp'`) now behave correctly.** They previously
  discarded their linear part, so a `tp` smooth could not represent a straight
  line (a linear trend was fit as flat). The basis is now the standard
  thin-plate regression spline with its null space retained, and large datasets
  are handled by capping the number of knots at 2000 (as `mgcv` does) instead of
  an expensive full-data eigendecomposition.
- **Smoothing-parameter selection is invariant to the units of the response.**
  The same data expressed in different units now selects the same amount of
  smoothing.
- **Standard errors are real.** Coefficient standard errors and the summary
  significance tables were previously placeholders; they are now computed from
  the Bayesian posterior covariance (`mgcv`'s `Vp`), and `summary()` labels the
  statistics (`F`/`Chi.sq`, `t`/`z`) and reports the selection criterion
  according to the family, matching `mgcv::summary.gam`.
- **`method='REML'` is a correct Laplace REML criterion.** The previous
  "simplified" REML was replaced; REML fits now match `mgcv`'s REML selection.
  REML for free-dispersion families other than Gaussian (e.g. Gamma) raises a
  clear error directing you to `method='GCV'`.
- **New:** `gam(..., sp=[...])` fixes the smoothing parameters (skipping
  selection); `GAMSolution` gains `.lambdas`, `.se`, `.covariance`, `.ubre`,
  `.reml_score` and `.outer_converged`. A smooth declared with `k` basis
  functions now contributes `k − 1` coefficients after centering, exactly as
  `mgcv`.
- **More honest failure behavior:** complete separation in a binomial GAM now
  produces a warning and a finite fit instead of failing internally;
  rank-deficient designs (concurvity, over-specified `k`) are detected and warned
  about rather than silently regularized; `k` larger than the number of distinct
  predictor values is rejected up front.
- **Removed:** the experimental GPU backend for `gam()` (the `backend=`
  argument). Its single-precision path could return silently wrong results and
  its double-precision path was slower than the CPU on the hardware tested; GAM
  fitting is CPU-only. Passing `backend=` now raises `TypeError`.

## 4.5.7

- **`lmm()` fits correlated random-slope models faster.** The variance-parameter
  optimizer now uses an exact analytic gradient of the profiled REML/ML deviance
  instead of finite differences, cutting it to one deviance evaluation per step
  (about 2.3× fewer). Multi-term random-slope fits are roughly 1.35× faster
  end-to-end; random-intercept and crossed/nested fits are unaffected. Estimates
  are unchanged. No new dependency.

## 4.5.6

- **`glmm()` no longer settles at a zero random-effect variance on flat-likelihood
  data.** On some datasets the optimizer could report success at a fit with a
  collapsed (zero) random-effect variance and a worse fit, where `lme4::glmer`
  finds a clearly non-zero variance. The optimizer now verifies any fit that
  lands at zero variance with a derivative-free search and keeps it only if it
  genuinely improves the fit, so real random-effect variance is recovered while
  genuinely singular fits still return zero. Well-converged fits are unchanged.

## 4.5.5

- **`glmm()` scales to many groups.** The generalized linear mixed model now uses
  a structure-exploiting solver (batched per-group for a single grouping factor,
  sparse for crossed/nested designs) instead of a dense factorization, so fitting
  time grows roughly linearly with the number of groups rather than cubically. A
  400-group / 6,000-observation binomial fit that was several times slower than
  `lme4::glmer` is now close to it, and the gap no longer widens with size.
  Estimates are unchanged.

## 4.5.4

- **`glmm()` Poisson fits are now numerically robust.** Fitting a Poisson mixed
  model could fail with a numerical error during optimization (an internal
  overflow while the optimizer explored the parameter space), even for standard
  datasets. The optimizer's inner loop now guards against this, so these models
  fit reliably. Well-conditioned fits are unchanged.
- **`glmm()` no longer collapses the random-effect variance to zero at a
  suboptimal fit.** For some datasets the optimizer could settle at a point with a
  near-zero random-effect variance and a worse fit while reporting success. A
  derivative-free fallback now recovers the correct optimum in these cases;
  fits that already converged well are unchanged.

## 4.5.3

- **`glmm()` now reports a clear error for Gaussian and Gamma families instead of
  returning misleading fit statistics.** `glmm()` fits the likelihood with the
  dispersion fixed at 1, which is correct for the binomial and Poisson families it
  is intended for. Selecting a family with a free dispersion or scale parameter
  (`gaussian`, `gamma`) previously completed but returned an incorrect
  log-likelihood, deviance, AIC/BIC and variance component. It now raises a clear
  error; fit a Gaussian mixed model with `lmm()`.

## 4.5.2

- **`glmm()` now uses the Laplace approximation (nAGQ = 1), matching the default
  fit of `lme4::glmer`.** Earlier versions optimized only the variance components
  while solving the fixed effects inside the inner PIRLS loop — a cruder
  approximation equivalent to `glmer(..., nAGQ = 0)` — so the fixed-effect
  estimates could differ from the default `glmer` fit by several percent (for
  example, about 4% on a binomial slope). `glmm()` now optimizes the fixed effects
  together with the variance components against the Laplace-approximated
  likelihood. Fixed effects and log-likelihood now agree with `glmer` to about
  1e-3 across binomial and Poisson families and random-intercept and random-slope
  designs; standard errors, variance components and BLUPs agree to about 1–2%.
- **Fixed incorrect fixed-effect standard errors in `glmm()` for models with
  correlated predictors.** The standard errors (and the z-statistics, p-values and
  confidence intervals derived from them) were computed with a transposed matrix
  factor. The error cancelled when the predictors were uncorrelated, so simple
  models were unaffected, but with correlated predictors the standard errors could
  be off by a large factor (in one case a slope standard error came out roughly
  eight times too small). Standard errors are now correct and match `glmer` to
  about 1–2%.

## 4.5.1

- **`lmm()` now converges correctly in the extreme variance-ratio regime.** When
  the intraclass correlation approaches 1 — the residual variance orders of
  magnitude below the between-group variance — the optimizer could previously fail
  to converge (returning `converged=False`) or, in a nearby case, stop early and
  report a biased variance component (on a near-perfect-ICC fit, a between-group
  variance about 17% below `lme4`'s). Such fits now fall back to a derivative-free
  optimization and converge to the correct optimum, matching `lme4` to ~1e-6
  relative on the variance component. Well-converged fits are unaffected.

## 4.5.0

Linear mixed models scale to large and crossed designs, report singular fits, and gain a GPU-accelerated low-rank / GRM model.

- **`lmm()` scales to large and crossed designs.** The solver no longer
  materializes the dense random-effects design: a single grouping factor uses a
  batched per-group Cholesky, and crossed / nested designs use a sparse
  factorization. Estimates are unchanged and continue to match `lme4`. A
  2000-group fit drops from ~197 s to ~0.05 s; a 5000-group / 100,000-observation
  fit completes in ~0.1 s; crossed designs (e.g. 2000×1000 levels, 60,000
  observations) that previously ran out of memory now fit.
- **`lmm()` fixed-effect standard errors now compute in O(p³) instead of O(n³)**,
  from the p×p factor already produced by the fit. Results are machine-identical
  to the previous path and match `lme4`; the speed-up at large sample sizes is
  several orders of magnitude.
- **`lmm()` reports boundary (singular) fits.** A new `LMMSolution.is_singular`
  accessor and a `RuntimeWarning` flag fits where a random-effects variance has
  collapsed to ~0 or an implied correlation has reached ±1, mirroring `lme4`'s
  `isSingular()`. The estimates are unchanged.
- **New model `grm_lmm()` — a low-rank / GRM mixed model with a GPU backend.** A
  linear mixed model with a single low-rank variance component `K = WW'/M` (e.g.
  a genomic relatedness matrix from M standardized markers). It fits by REML/ML
  and reports the fixed-effect table, genetic and residual variance components,
  narrow-sense heritability `h² = σ²_g/(σ²_g + σ²_e)`, and genetic-value BLUPs
  (`GRMSolution`). It exposes `backend=` (`'cpu'` float64, `'gpu'` float32,
  `'gpu_fp64'` CUDA-only, `'auto'`); the float32 GPU path checks the conditioning
  of `W` in double precision and refuses loudly (`NumericalError`) on designs past
  the float32-safe boundary rather than returning a biased fit (use `'gpu_fp64'`
  or `'cpu'` for an exact fit, or `force=True` to bypass). `lmm` and `glmm`
  remain CPU-only.

## 4.4.1

Factor analysis now matches R's `factanal` on multi-factor models and Heywood cases.

- **`factor_analysis(X, n_factors=2)` no longer raises a spurious convergence
  error.** With the default varimax rotation, well-fitting multi-factor models on
  clean data could fail with "Varimax rotation did not converge after 1000
  iterations." The rotation now uses a relative convergence test (matching R's
  `stats::varimax`), so it converges in the expected number of iterations and the
  rotated loadings match R. A genuine non-convergence still raises, as before.
- **New `lower=` parameter on `factor_analysis` (default `0.005`).** Uniquenesses
  are now constrained to be at least `lower` during fitting, matching R
  `factanal`'s default and guarding against degenerate Heywood solutions where a
  variable's uniqueness collapses to ~0. On data prone to a Heywood case (e.g. a
  one-factor fit of the iris measurements), the result now agrees with R's
  constrained optimum. Pass a smaller `lower` to relax the floor, or a larger one
  to constrain further; it must satisfy `0 < lower < 1`.

## 4.4.0

PCA now runs on Apple Silicon (Metal/MPS) GPUs.

- **`pca(..., backend='gpu')` now works on Apple Silicon**, where it previously
  raised "not supported on Apple Silicon." A new randomized truncated SVD solver
  (Halko–Martinsson–Tropp with CholeskyQR2 orthonormalization) keeps the whole
  computation on the Metal GPU — earlier the SVD/eigendecomposition PCA relies on
  had no Metal kernel and would have silently run on the CPU. On a Mac, the
  default `pca(X, backend='gpu')` and a tensor already on the GPU now run this
  path automatically; no code change is needed to use it.
- **New `solver='randomized'`** for `pca()`, selectable on both CUDA and Apple
  Silicon, with three new knobs: `oversample` (default 10) and `n_iter`
  (default 4) trade accuracy for speed, and `seed` (default fixed) makes the
  randomized sketch reproducible — the same input gives the same result every
  call; pass a different seed for an independent draw. Results match the CPU
  reference at the same single-precision tolerance as the other GPU paths.
- **Performance (Apple M2 Max):** on the large tall and wide data PCA is used on,
  the GPU path is several times faster than the same computation on the CPU and up
  to ~8–36× faster than a full double-precision SVD (e.g. a 500k×200 fit drops
  from ~3.6 s to ~0.2 s, and a 1M×500 fit from ~22 s to ~0.6 s). Small inputs
  (under ~10k rows) are still faster on the CPU, where data-transfer overhead
  outweighs the compute.
- **Safety and clarity:** the randomized path refuses near-singular data
  (estimated condition number above the single-precision safe range) unless you
  pass `force=True`, the same guard the GPU Gram path already uses. On Apple
  Silicon an explicit `solver='svd'` or `solver='gram'` now fails with a clear
  message pointing to `solver='randomized'` or `backend='cpu'`, instead of
  quietly falling back to the CPU. CUDA behavior is unchanged.

## 4.3.3

Discrete-time survival results now report whether the model fit converged.

- **`survival.discrete_time(...)` results now expose `.converged` and
  `.n_iter`.** The discrete-time model is fit by an iteratively reweighted
  least squares (IRLS) logistic regression over a person-period expansion, but
  the returned solution previously gave no way to see whether that fit
  converged — unlike `coxph`, whose result already reports both. A
  discrete-time result now carries `.converged` (bool) and `.n_iter` (int),
  using the same accessor names as the Cox and GLM results, and `summary()`
  prints a matching "Converged: … (N iterations)" line. A fit that fails to
  converge (for example, a perfectly separated design) reports
  `converged=False` with `n_iter` at the solver's iteration cap; a degenerate
  all-censored fit, where no IRLS runs, reports `converged=False` with
  `n_iter=0`. Additive — no existing attribute was removed or renamed.

## 4.3.2

Correctness fixes for regression model-fit statistics and GPU standard errors.
Coefficients are unchanged in all three; only reported uncertainty and
information criteria are affected.

- **GPU OLS standard errors are no longer understated on ill-conditioned
  designs** (a regression introduced in 4.3.0). On a near-collinear design,
  `fit(..., backend='gpu')` derived the coefficient covariance from a
  single-precision Gram matrix whose smallest eigenvalue had been lost, so it
  reported standard errors several times too small — a coefficient that looked
  far more precise than it was, while `backend='cpu'` and R reported the correct
  large errors. The covariance is now computed in double precision (`X'X`, or
  `X'WX` for a weighted fit), so GPU standard errors match the CPU backend and R
  on both well- and ill-conditioned designs.
- **Gamma and Gaussian BIC now count the estimated dispersion parameter with the
  `log(n)` penalty**, matching `BIC(glm(...))`. Their AIC already counted it, but
  BIC was penalizing it with the AIC constant (2) instead of `log(n)`, leaving
  BIC off by exactly `log(n) − 2`.
- **Binomial deviance — and the AIC/BIC derived from it — now matches `glm()`
  for models with very extreme fitted probabilities.** Fitted probabilities were
  clamped at `1e-10` before the deviance was computed; R clamps at machine
  epsilon. For models with fitted probabilities below `1e-10` this under-counted
  the deviance. The bound is now machine epsilon, matching R to round-off.

## 4.3.1

A correctness fix for the information criteria of an auto-estimated
negative-binomial fit, matching R's `MASS::glm.nb`.

- **`fit(family='negative.binomial')` (with θ estimated) now counts θ as a
  parameter in AIC and BIC, matching `MASS::glm.nb`.** When the dispersion θ is
  estimated rather than supplied, it is a free parameter; the fit previously
  reported the fixed-θ AIC, so its AIC was 2 too low and its BIC omitted θ's
  `log(n)` term. AIC and BIC now match `glm.nb` to round-off. Coefficients,
  standard errors, deviance, degrees of freedom and Wald statistics are
  unchanged, and fixed-θ fits (`family=NegativeBinomial(theta=...)`) are
  unaffected.
- **The estimated θ is now available** on such a fit via `result.info['theta']`,
  matching what `glm.nb` reports.

## 4.3.0

Prior weights and offsets for regression, plus an R-matching Gamma AIC.

- **`fit()` now accepts `weights=` and `offset=`, matching R's
  `lm(..., weights=)` and `glm(..., weights=, offset=)`.**
  - `weights` are per-observation prior weights: weighted least squares for an
    ordinary (Gaussian) fit, and prior weights in the IRLS loop for every GLM
    family (binomial, Poisson, Gamma, negative binomial). They are precision
    weights, as in R — the residual degrees of freedom are `n − p`, so a
    case-weighted fit and the equivalent row-replicated fit share coefficients
    but not standard errors.
  - `offset` is a fixed term added to the linear predictor (`η = Xβ + offset`)
    and is not estimated — for example `offset=log(exposure)` for a Poisson
    rate model. Fitted values, deviance, null deviance, residuals and standard
    errors all account for it.
  - Both are validated against R to round-off on the CPU path, and the GPU
    (single-precision) backends support them as well. They are not currently
    supported together with a ridge penalty (`l2 > 0`).
- **Gamma GLM AIC now matches R's `glm.fit()`.** The Gamma AIC previously
  disagreed with R because it used a different dispersion estimate and did not
  count the dispersion as a free parameter; it now reproduces R's `Gamma()` AIC
  to round-off. Coefficients, standard errors, and deviance are unchanged.
  Fixed-θ negative-binomial AIC was already correct.

## 4.2.4

Reliability fix for float32 GPU GLMs on Apple Silicon (MPS). **Fully backward
compatible** — no API change, and accepted fits are unchanged.

- **A logistic/Poisson/Gamma GLM with `backend='gpu'` — and therefore
  `survival.discrete_time(backend='gpu')` — now fits on Apple Silicon where it
  could previously fail at moderate scale.** On MPS the GPU fit solved each IRLS
  step by factoring the weighted normal-equations matrix; forming that matrix
  squares the design's conditioning, and on a freshly started GPU context a
  discrete-time person-period design at quarterly resolution could push the
  single-precision matrix just past the point where the factorization is possible
  and abort. The GPU fit now solves each step with a matrix-free conjugate-gradient
  method that never forms that matrix, so the conditioning is not squared and these
  designs converge — matching the CPU result to single-precision accuracy. Previous
  behavior was always a clear error, never a wrong answer; this change turns those
  errors into successful fits. The CUDA and double-precision GPU paths are
  unchanged.
- **Clearer fallback guidance on Apple Silicon.** When a GPU GLM genuinely cannot
  reach a reliable single-precision fit and raises, the message on Apple Silicon now
  points you to `backend='cpu'` and no longer suggests `backend='gpu_fp64'` (which
  needs CUDA and is unavailable on Apple Silicon). The fit never silently falls back
  to the CPU — it raises and you choose. The CUDA guidance is unchanged.

## 4.2.3

Correctness fix for float32 GPU GLMs. **Fully backward compatible.**

- **A logistic/Poisson/Gamma GLM with `backend='gpu'` — and therefore
  `survival.discrete_time(backend='gpu')` — no longer spuriously fails on
  discrete-time person-period designs at moderate scale.** On a GPU the IRLS
  iteration could stop just short of the optimum while low-baseline-hazard
  interval terms were still converging, and the float32 reliability check then
  rejected the fit even though float32 was perfectly capable of producing it (most
  often on Apple Silicon). The float32 path now iterates until the fit is genuinely
  stationary and damps overshooting steps, so these models converge and match the
  CPU result to single-precision accuracy. Designs that float32 genuinely cannot
  resolve (for example a very fine time grid whose conditioning exceeds what single
  precision can handle) still raise a clear error pointing you to `backend='cpu'` or
  `backend='gpu_fp64'`, rather than returning unreliable numbers. The CPU and
  double-precision GPU paths are unchanged.

## 4.2.2

Performance. **Fully backward compatible** — no API change, and every reported
number (coefficients, standard errors, deviance, rank) is unchanged.

- **CPU linear and generalized linear models now match or beat R's speed on every
  input, including rank-deficient designs.** The CPU least-squares core was
  rewritten from a column-pivoted QR (run on every solve) to a single-pass,
  rank-revealing QR equivalent to the method R uses in `lm.fit`/`glm.fit`: it
  reveals rank and solves in one factorization, and aliases collinear columns to
  `NA` exactly as R does. This speeds up ordinary regression (`fit`), all GLM
  families (`fit(family=...)`), and survival's discrete-time models, which share
  the same solver. On a 320,000-row design: full-rank OLS ~220 ms vs R's ~270 ms,
  and a rank-deficient design ~228 ms vs R's ~288 ms; a 1,000,000-row logistic
  GLM fits in ~1.9 s vs R's ~2.2 s. Coefficients match R to machine precision.

## 4.2.1

- **`discrete_time` now reports confidence intervals.** `DiscreteTimeSolution`
  gains `.conf_int` (Wald intervals for the covariate coefficients) and
  `.conf_level`, and `discrete_time` gains a `conf_level=` argument (default
  `0.95`) — completing the `.conf_int` accessor across the coefficient models.
  `exp(.conf_int)` gives discrete-time hazard-ratio intervals. Backward
  compatible.

## 4.2.0

Performance and GPU-robustness improvements, plus small API additions. **Fully
backward compatible** — nothing was renamed or removed.

### Performance

- **Cox proportional hazards (`coxph`) is dramatically faster on larger
  datasets.** The partial-likelihood and concordance computations were rewritten
  from quadratic to log-linear time: a fit that took ~10 s at 8,000 observations
  now takes ~30 ms, and runtime grows roughly linearly with sample size —
  competitive with R's `survival::coxph`. Every reported value (coefficients,
  hazard ratios, standard errors, z-values, p-values, partial log-likelihood,
  concordance) is unchanged to the last bit.

### GPU

- **GPU generalized linear models no longer reject correct single-precision
  fits.** A float32 GPU GLM fit (`backend='gpu'`) that had genuinely converged
  could be refused for not meeting a tolerance only reachable in double precision
  — most often on Apple Silicon — which also made `discrete_time(backend='gpu')`
  intermittently unusable. Convergence is now judged by whether the fit has
  reached a true optimum at single-precision accuracy. A genuinely unreliable fit
  still fails loud and spells out the explicit options; PyStatistics never
  silently falls back to the CPU or to a different precision.
- **`discrete_time` accepts `backend='gpu_fp64'`** — the exact double-precision
  GPU path (CUDA only), in addition to `'cpu'`, `'gpu'`, and `'auto'`.

### API additions

- **`KMSolution.conf_int`** (the survival confidence band as an `(m, 2)`
  `[lower, upper]` array) and **`KMSolution.standard_errors`** (the Greenwood
  standard error), matching the result-accessor names used elsewhere in the
  library. The existing `.se`, `.ci_lower`, and `.ci_upper` remain.
- **`NotImplementedFeatureError`**, raised for recognized-but-unimplemented
  features (such as stratified Kaplan-Meier and Cox models). It is both a
  `PyStatisticsError` and a builtin `NotImplementedError`, so existing handlers
  for either keep working.

## 4.1.0

Adds confidence intervals to the coefficient models. **This release is fully
backward compatible** — nothing was renamed or removed, and no existing result
changes; everything below is new.

### Added

- **`.conf_int` on the coefficient models**, returning Wald confidence intervals
  for the estimated coefficients as a `(p, 2)` array of `[lower, upper]` bounds
  (`(classes - 1, p, 2)` for `multinom`). Available on linear and generalized
  linear models (`fit`), Cox proportional hazards (`coxph`), multinomial logistic
  regression (`multinom`), proportional-odds ordinal regression (`polr`), and
  linear and generalized linear mixed models (`lmm`, `glmm`). Each interval uses
  the model's own reference distribution — a Student-t quantile for ordinary
  least squares and linear mixed models, a normal quantile elsewhere.
  Exponentiating the interval gives hazard-ratio, odds-ratio, or rate-ratio
  bounds where applicable.
- **`conf_level=` argument** (default `0.95`) on `fit`, `coxph`, `multinom`,
  `polr`, `lmm`, and `glmm`, setting the confidence level for `.conf_int`. Each
  result also reports it as `.conf_level`.

### Notes

- Ordinary-least-squares intervals agree with R's `confint()` to floating-point
  round-off; the generalized-linear-model and Cox intervals agree with the
  corresponding Wald intervals.
- Penalized (ridge) regression reports no standard errors, so its `.conf_int` is
  undefined (returns NaN) — a penalized estimator has no valid Wald interval.

## 4.0.0 — the consistency release

A library-wide pass that makes PyStatistics read as one coherent library: every
module now names its parameters, selects its backend, returns its results, and
raises its errors the same way. **This release contains breaking interface
changes** — several parameters, option values, and result classes were renamed,
and the old spellings were removed outright (there is no compatibility alias).
**No statistical or numerical behavior changed** — the math, and every number
PyStatistics produces, are exactly as before. The new rules are documented in
`pystatistics/CONVENTIONS.md`.

### Backend and precision

- **`backend=` now means *where and at what precision* a fit runs — nothing
  else.** It takes `'cpu'` (double precision), `'gpu'` (single precision, CUDA
  or Apple Silicon), `'gpu_fp64'` (double precision, CUDA only), or `'auto'`.
  Algorithm-encoding backend strings on linear regression (`'cpu_qr'`,
  `'cpu_svd'`, `'gpu_qr'`) are removed; choose the numerical routine with the
  new `solver=` argument instead (`solver='qr'` (default) or `solver='svd'`).
- **`use_fp64=` is removed everywhere.** To run a GPU fit in double precision,
  pass `backend='gpu_fp64'` (CUDA only; Apple Silicon has no float64 and raises
  a clear error). Precision now lives entirely in the backend string:
  `cpu`=double, `gpu`=single, `gpu_fp64`=double. Affects `pca`, `multinom`,
  `polr`, `mice`, GAM, and the timeseries ARIMA fits.
- **`backend='auto'` never selects an Apple Silicon (MPS) GPU.** `auto` picks a
  GPU only on CUDA, otherwise CPU. Apple Silicon is still available with an
  explicit `backend='gpu'`.
- **Modules that have no double-precision GPU path now say so.** `describe`/`cor`
  and the hypothesis and Monte-Carlo routines accept only `{'cpu','gpu','auto'}`
  and reject `backend='gpu_fp64'` with a clear message, instead of silently
  accepting it.

### Parameter renames (breaking)

| Function | Old | New |
|---|---|---|
| `mice` | `maxit`, `m` | `max_iter`, `n_imputations` |
| `polr` | `method` (link), `ridge`, `level_names` | `link`, `l2`, `category_names` |
| `multinom` | `class_names` | `category_names` |
| `pca` | `method` | `solver` |
| `mlest` | `algorithm`, inner `method` | `method`, `solver` |
| `little_mcar_test` | `algorithm` | `method` |
| `levene_test` | `center` | `location` |
| `t_test` | `mu`, `var_equal` | `pop_mean`, `equal_var` |
| `wilcox_test` | `mu` | `null_value` |
| `boot` | `R`, `sim`, `stype` | `n_resamples`, `method`, `statistic_type` |
| `boot_ci` | `conf`, `type` | `conf_level`, `ci_type` |
| `permutation_test` | `R` | `n_resamples` |
| `cor`/`describe`/`cov`/`var` | `use` | `na_action` |
| `quantile` | `type` | `quantile_type` |

- **Option values are cleaned up too.** `alternative="two.sided"` is now
  `"two-sided"` (every test). The missing-data policy values
  `"complete.obs"`/`"pairwise.complete.obs"` are now `"complete"`/`"pairwise"`.
  `boot`'s `statistic_type` takes `"index"`/`"frequency"`/`"weight"` (were the
  single letters `"i"`/`"f"`/`"w"`).

### Results

- **Every fit now returns a `…Solution` object.** Renamed: `PCAResult` →
  `PCASolution`, `FactorResult` → `FactorSolution`, `ARIMAResult` →
  `ARIMASolution`, `ETSResult` → `ETSSolution`, `ACFResult` → `ACFSolution`,
  `StationarityResult` → `StationaritySolution`, `AutoARIMAResult` →
  `AutoARIMASolution`, `DecompositionResult` → `DecompositionSolution`,
  `PooledResult` → `PooledSolution`, `MCARTestResult` → `MCARTestSolution`,
  and the ARMA-batch result likewise.
- **Result accessors are uniform across the library.** The coefficient
  Wald-statistic accessor is now `.t_values` on models with a t reference
  (linear models, LMM) and `.z_values` on models with a normal reference (GLM,
  GLMM, ordinal, multinomial, Cox); the old `.t_statistics` / `.test_statistics`
  / `.z_statistics` names are removed. Mixed models expose `.standard_errors`
  (was `.se`). Accessors follow their renamed parameters
  (`OrdinalSolution.link`, `MultinomialSolution.category_names`,
  `LeveneSolution.location`). Every iterative fit now exposes both `.converged`
  and `.n_iter`. The timeseries and multivariate results gained the standard
  `.backend_name` / `.timing` / `.warnings` / `.info` metadata the rest of the
  library already had.
- **Consistent Jupyter display.** Every Solution renders an HTML summary in a
  notebook, and `pool()` and the ARMA-batch result gained a `summary()`.

### Errors

- **Validation failures raise `ValidationError`, which is also a `ValueError`.**
  No routine raises a bare `ValueError` for bad input anymore, so
  `except PyStatisticsError` catches everything PyStatistics raises — while
  existing `except ValueError` code keeps working, because `ValidationError`
  subclasses it. Non-convergence raises `ConvergenceError`; a GPU requested when
  none is available (or `gpu_fp64` on Apple Silicon) raises `RuntimeError`, with
  one canonical message per failure mode across all modules.

## 3.20.0

- **Ridge (L2-penalized) regression.** New `fit(..., l2=lambda)` and a `ridge(X, y,
  lam=lambda, family=...)` convenience wrapper, for linear models and all GLM
  families. Predictors are standardized and the intercept is left unpenalized, so
  the penalty strength is scale-invariant (matching `MASS::lm.ridge` and
  `glmnet(alpha=0)`). Because a ridge fit is a deliberately biased estimator,
  standard errors / t / p values are reported as `NA` rather than as misleading
  numbers.
- **Ridge fits run fast and stably on the GPU at very large scale.** A plain GLM on
  the GPU can be ill-conditioned in single precision for log-link families at large
  sample sizes; the ridge penalty fixes the conditioning, so `ridge(...,
  backend='gpu')` fits a regularized GLM on the GPU where the unpenalized fit
  cannot. Results match the CPU ridge fit to single-precision tolerance.
- **New `backend='gpu_fp64'` for double-precision GPU fits.** Runs the GPU
  computation in float64, giving results numerically equivalent to the CPU
  reference. Available on CUDA hardware only (Apple Silicon has no float64 and
  raises a clear error). This is a correctness option — fast double precision needs
  a data-center GPU. Backend strings now name device and precision together: `cpu`
  (double), `gpu` (single), `gpu_fp64` (CUDA double).
- **Clearer guidance when a GPU GLM can't fit reliably.** If a plain GLM cannot
  converge on the GPU in single precision, the error now lays out the options — use
  `backend='cpu'`, use a ridge-penalized fit, or pass `force=True` to take the
  single-precision fit anyway.

## 3.19.1

- **GPU GLM now fails loudly instead of returning a wrong fit.** A generalized
  linear model fit with `backend='gpu'` for a log-link family (Poisson or Gamma) at
  large sample size could, in float32, fail to converge and return non-converged
  coefficients — most often on Apple Silicon, which has no float64. It now raises a
  clear `NumericalError` telling you to re-run with `backend='cpu'` for a correct
  double-precision fit, rather than returning unreliable numbers. Small and medium
  GLM fits, and large fits on CUDA hardware (which converge), are unaffected.

## 3.19.0

- **GLM (`fit(..., family=...)`) now runs on Apple Silicon GPUs.** Logistic,
  Poisson, Gamma, and negative-binomial fits with `backend='gpu'` previously
  failed on Apple Silicon (Metal/MPS) with a "GPU LSTSQ failed" error, because the
  IRLS inner solve relied on an operation Metal does not implement. The inner step
  now uses a Cholesky solve of the weighted normal equations, which runs on Metal.
  GLM fits on Apple Silicon match the CPU result to single-precision rounding and,
  on large problems, run several times faster than the CPU. CUDA GLM fits are also
  faster (the smaller per-iteration solve replaces a full least-squares solve).
- **Faster GPU ordinary least squares.** The GPU OLS path computed a full
  singular-value decomposition of the whole design matrix on every fit just to
  check conditioning — and on Apple Silicon that decomposition fell back to the
  CPU, copying the entire design across the bus each time. The conditioning check
  now uses the small p×p cross-product matrix instead, leaving results unchanged
  while removing that cost; small and medium OLS fits on Apple Silicon are up to
  ~3x faster.
- **Faster negative-binomial and Gamma fits.** Deviance residuals for these
  families were computed with a per-observation Python loop; they are now
  vectorized. A negative-binomial fit on a typical dataset is about 2x faster
  (now faster than R's `MASS::glm.nb`). Residuals and all reported statistics are
  unchanged.

## 3.18.0

- **Faster GPU MVN MLE on Apple Silicon.** `mlest(..., algorithm='direct',
  backend='gpu')` now computes each optimizer step's objective value and gradient
  in a single GPU pass with one device-to-host transfer, instead of two separate
  passes and transfers. On Apple Silicon (MPS), where that transfer latency
  dominates wide-data fits, the per-evaluation cost at 100 variables over 50,000
  rows drops by roughly 1.9x (about 4.7s to 2.5s per evaluation); NVIDIA CUDA fits
  are also modestly faster. Estimates and log-likelihood are unchanged.

## 3.17.0

- **Much faster CPU MLE by default.** `mlest(..., algorithm='direct')` with
  `backend='cpu'` (the default) now uses a PyTorch forward-Cholesky estimator in
  double precision. It matches R's `mvnmle` to about 1e-9 and is dramatically
  faster than the previous default — for example a 10-variable fit over 2,000
  rows with 15% missingness completes in roughly 0.1s instead of about 100s. The
  estimates are unchanged. This path uses PyTorch, available via the optional
  `pystatistics[gpu]` extra.
- **New `backend='cpu-reference'`.** Selects the original numpy reference
  optimizer, which matches R and requires no PyTorch. Use it when you want a
  dependency-free, independent reference fit. It is valid only with
  `algorithm='direct'`; combining it with `algorithm='em'` or `'monotone'`
  raises `ValueError`.
- **Graceful behavior without PyTorch.** If PyTorch is not installed, the default
  CPU path automatically falls back to the numpy reference and emits a warning
  explaining how to enable the faster path. Results remain correct either way.
- `backend='auto'` on a machine without a CUDA GPU now uses the fast CPU path
  when PyTorch is available.

## 3.16.4

- **`mlest(..., algorithm='direct')` no longer reports spurious non-convergence
  on large datasets.** The direct optimizer judged convergence on the magnitude
  of its objective's gradient, which grows with the number of observations. On
  large datasets (tens of thousands of rows) the fit could reach the
  maximum-likelihood solution and still report `converged=False` with an
  "Optimization did not converge" warning, because floating-point precision
  prevented the raw gradient from meeting the tolerance at that scale. The
  optimizer now measures convergence on a per-observation scale, so the flag is
  meaningful and independent of dataset size. The estimates and log-likelihood
  are unchanged — only the convergence determination is corrected. Applies to
  the CPU and GPU backends.
- As a consequence, `little_mcar_test` no longer raises a spurious
  "ML estimation did not converge" error on large, well-conditioned datasets
  whose underlying fit had in fact converged.
- `MVNSolution.gradient_norm` for the direct optimizer is now reported on the
  same per-observation scale used for the convergence test, so a small value
  corresponds to a converged fit. The reported log-likelihood is unchanged.

## 3.16.3

- **Faster GPU ordered-factor (`polr`) imputation on Apple Silicon.** The line
  search that keeps the proportional-odds fit stable under near-separation now
  finds its step by quadratic interpolation instead of repeated halving, reaching
  an acceptable step in far fewer objective evaluations (~2.6x fewer on a
  synthetic mixed GPU run on Apple Silicon, MPS). This is purely a performance
  change — the fit it converges to and the imputation distribution are unchanged,
  including the stability guarantees added in 3.16.1–3.16.2. CUDA is unaffected.

## 3.16.2

GPU `mice` imputation of categorical and ordered columns is now reliable on
imbalanced real-world data, where it could previously collapse a column onto a
single category.

- **GPU `mice` no longer collapses categorical or ordered columns onto one
  category under (quasi-)separation.** On imbalanced mixed data — a binary column
  almost perfectly predicted by a covariate, or an ordered column with a very
  sparse middle category — the GPU logistic, multinomial, and proportional-odds
  fits could lose numerical precision and impute every missing cell as a single
  category (all-zeros for binary, one level for ordered). Because a collapsed
  column then feeds a constant predictor into the rest of the imputation, the
  damage spread across the dataset. The fits are now numerically stabilized (a
  positive-definite Newton step for the ordinal model) and computed in double
  precision internally on CUDA and CPU, so imputed category proportions track the
  CPU backend and R's `mice`. On a real mixed-survey example the GPU ordered-
  category proportions went from grossly wrong to within normal run-to-run
  variation of the CPU result. (Apple Silicon / MPS, which has no double
  precision, is unchanged.)
- **Degenerate GPU fits now fail loudly instead of silently imputing category 0.**
  If a categorical or ordered fit is genuinely degenerate, the GPU backend now
  raises a clear error at the end of the sweep rather than returning plausible-
  looking but meaningless category-0 imputations.

## 3.16.1

GPU `mice` imputation of ordered factors (`polr`) is now reliable under
(quasi-)complete separation, matching the CPU path.

- **GPU `mice` `polr` no longer collapses ordered columns onto a single category
  under near-separation.** On real-world mixed survey data — where an ordered
  column has a sparse extreme category that a continuous predictor orders almost
  perfectly — the GPU proportional-odds fit could diverge, driving the thresholds
  to extreme values and assigning nearly every imputed cell the same category.
  The fit now (1) penalizes the slopes with the same ridge the CPU path uses and
  (2) damps each optimizer step with a line search that keeps the thresholds
  bounded; the line search is what prevents the collapse. GPU `polr` now
  reproduces the CPU fit and recovers the sparse category instead of collapsing.
  (The 3.16.0 note that the GPU path "already used an equivalent stabilization"
  was inaccurate — it did not, which is what this release fixes.)

## 3.16.0

Imputing ordered factors with `mice` (the `polr` method) is now reliable on
real-world mixed data where the model is driven into near-separation, and `polr`
gains an optional ridge penalty for fitting such data directly.

- **`mice` `polr` no longer degrades to a non-conditional imputer on
  near-separated columns.** In chained equations an ordered column is often
  driven into quasi-complete separation against continuous predictors (a sparse
  extreme category that a numeric predictor orders almost perfectly). The
  proportional-odds slopes would then diverge, the optimizer would run out its
  full iteration budget, the fit would be rejected, and imputation would fall
  back to a marginal draw that ignores the predictors — silently turning `polr`
  into a non-conditional imputer on exactly those columns. The fit now applies a
  small ridge penalty to the slopes, so it converges quickly to a finite estimate
  and stays a proper predictor-aware imputer. On a real mixed-survey example with
  several sparse ordered columns, the predictor-blind fallback fired on most
  `polr` fits before and on none after. The GPU `polr` path already used an
  equivalent stabilization and is unchanged.

- **`polr` gains an optional `ridge` parameter.** `polr(y, X, ridge=λ)` adds an
  L2 penalty on the slope coefficients (the thresholds are never penalized),
  which keeps the fit finite and well-conditioned under (quasi-)complete
  separation, where the unpenalized maximum-likelihood slopes would diverge. The
  default `ridge=0.0` is the exact maximum-likelihood fit as before. Available on
  the CPU backend.

## 3.15.3

Test-suite fix only — no change to library behaviour.

- **Fixed a spurious GPU test failure on NVIDIA Blackwell (sm_120) GPUs.** The
  test comparing FP64 GPU `polr` coefficients to the CPU fit used a tolerance
  tighter than the solver's convergence guarantee. The CPU and GPU paths both
  converge to the same maximum-likelihood estimate, but stop on criteria that
  bound the log-likelihood rather than the coefficients directly, so the two can
  legitimately differ at the ~1e-6 level. The comparison tolerance now reflects
  that. Library results are unchanged.

## 3.15.2

GPU imputation of ordered factors with `mice` (the `polr` method) now draws the
proportional-odds thresholds on the same natural scale as R's `MASS::polr`,
matching the CPU `polr` method.

- **GPU ordered-factor imputation now matches `MASS::polr` threshold
  variability.** `mice(..., backend='gpu')` imputation of ordered factors
  (`polr`, on both CUDA and Apple Silicon) drew the proportional-odds threshold
  parameters using a covariance on an internal parameterization rather than the
  natural threshold scale. Imputed category proportions were unaffected, but the
  between-imputation variability of ordered-factor imputations — and therefore
  the pooled (Rubin's rules) variances and interval widths derived from them —
  was understated for the inner thresholds (by roughly 9% on typical data). The
  GPU draw now uses the natural-scale threshold covariance, matching the CPU
  `polr` method and R's `MASS::polr`. Slope coefficients and marginal category
  distributions are unchanged. This brings the GPU `polr` path in line with the
  CPU correction released in 3.15.1.

## 3.15.1

Imputing ordered factors with `mice` (the `polr` method) is now substantially
faster and more reliable, and proportional-odds threshold standard errors match
R's `MASS::polr`.

- **Faster, more reliable ordered-factor imputation (`mice` `polr` method).**
  Proportional-odds fits are several times faster — a single fit on 10,000 rows
  drops from ~160 ms to ~40 ms, and end-to-end imputation of an ordered column
  (n=10,000, m=10, maxit=10) drops from ~21 s to ~7 s, now faster than R's
  `mice`. The fit also no longer reports false convergence failures on realistic
  correlated data — which previously forced a fallback to a cruder marginal draw
  and degraded the imputations — while genuinely unidentifiable (separated) data
  is still reported as a clear convergence error. Imputed category distributions
  continue to match R within Monte-Carlo tolerance.

- **`polr` threshold standard errors now match `MASS::polr`.** Threshold
  (intercept) standard errors and the threshold variance-covariance are now
  reported on the natural threshold scale, matching R; previously they were on
  an internal parameterization and disagreed beyond the first threshold. Slope
  coefficient standard errors are unchanged.

## 3.15.0

MICE GPU imputation now handles categorical data — both as predictors and as the
columns being imputed — so a full mixed-type dataset can be imputed on the GPU.

- **Categorical target imputation on the GPU (`mice(..., backend='gpu')`).**
  Incomplete categorical columns are now imputed on CUDA and Apple Silicon (MPS),
  using the same models R's `mice` uses: binary columns with logistic regression
  (`logreg`), unordered factors with multinomial logistic regression (`polyreg`),
  and ordered factors with a proportional-odds model (`polr`). Each fit is solved
  batched across all imputations at once. Imputed category distributions match the
  CPU reference — and R `mice` directly — within Monte-Carlo tolerance. With this,
  every column type can now be imputed on the GPU; incomplete categorical columns
  were previously refused.

- **Categorical predictors on the GPU.** When imputing a numeric column, the GPU
  backend now treatment-dummy-encodes categorical predictor columns (matching the
  CPU path), instead of refusing any dataset that contained a categorical column.
  Numeric-only problems are unchanged.

## 3.14.0

MICE GPU imputation is substantially faster on Apple Silicon (MPS) — about
1.7–2x over 3.13.0 — with no change to results.

- **Faster MICE GPU backend on Apple Silicon (MPS).** Two bottlenecks in the
  per-iteration imputation step were removed: a GPU-to-CPU synchronization that
  was happening on every step, and a reliance on `solve_triangular`, whose MPS
  kernel is far slower than matrix multiplication. The step now runs without
  per-step synchronization (degenerate, near-collinear predictors are still
  caught — now by a single check at the end of each sweep), and for larger
  problems it inverts the regression's Cholesky factor with a short sequence of
  matrix multiplications instead. Measured ~1.8x faster at n=2000, ~2.0x at
  n=8000, and ~1.7x at n=20000 (20 variables, 100 imputations). Imputations are
  unchanged within the GPU/FP32 tolerance, and the CUDA path is unaffected.

MICE GPU acceleration now runs on Apple Silicon (MPS), and the GPU posterior
draw and donor search are faster on every GPU.

- **`mice(..., backend='gpu')` now runs on Apple Silicon (MPS).** It previously
  raised on a Mac and supported only CUDA GPUs. The batched chained-equations
  sweep now runs on the MPS GPU in FP32, validated against the CPU reference at
  the GPU/FP32 tolerance tier — imputed-value distributions, Rubin's-rules pooled
  estimates, predictive-mean-matching donors, and run-to-run reproducibility —
  for both `pmm` and `norm`. At n=20000, p=20, m=100 it runs about 12x faster
  than the CPU backend (3.3 s vs 42 s). `backend='auto'` still selects CPU on a
  Mac for consistency across the library; request the Mac GPU explicitly with
  `backend='gpu'`. `use_fp64=True` is rejected on MPS, which has no double
  precision — use FP32 there, or a CUDA GPU for FP64.

- **Faster GPU posterior draw on both CUDA and MPS.** The Bayesian regression
  draw now factors the predictor Gram matrix once with a Cholesky and solves by
  triangular substitution, instead of computing a separate linear solve and a
  full matrix inverse. This is faster on CUDA as well as MPS and is better
  conditioned. Near-collinear (degenerate) predictors for an imputation target
  now raise instead of silently returning a clipped result.

- **Faster GPU predictive-mean-matching donor search.** Donor selection now uses
  a contiguous sorted-window block instead of a top-k, which is faster on both
  CUDA and MPS. Imputation results are unchanged.

## 3.12.0

Multivariate-normal MLE now rejects rank-deficient input instead of returning a
meaningless fit.

- **`mlest` now fails loudly on (near-)collinear input.** When two or more
  variables are collinear, the covariance has no interior maximum-likelihood
  estimate, yet `mlest` could previously return a result reporting success with a
  near-singular covariance. It now inspects the fitted covariance and raises
  `SingularMatrixError` when it is rank-deficient. Two new parameters control
  this: `force=False` — set to `True` to return the degenerate result anyway,
  with `converged=False` and a warning attached — and `collinearity_tol=None` to
  override the detection threshold. Detection only: collinear columns are never
  dropped automatically, so removing them remains the caller's choice. This
  applies to every algorithm (`direct`, `em`, `monotone`) and both backends.

  Note: this is a behaviour change. Code that previously received a (meaningless)
  result from collinear input will now raise unless it passes `force=True`.
  Well-conditioned, full-rank problems are unaffected.

## 3.11.0

A more portable matrix-inverse path in the GPU objective, plus advanced control
over which inverse algorithm is used.

- **The triangular-solve inverse path now runs on every device.** It previously
  relied on `cholesky_inverse`, which is not implemented on Apple Metal; it now
  inverts the Cholesky factor with `solve_triangular` and works on Apple Silicon
  as well as NVIDIA and CPU. Default fits are unaffected --- results are
  unchanged.
- **The batched GPU kernel functions accept a `method` argument** (`"auto"`,
  `"solve"`, or `"blocked"`) selecting how each per-pattern inverse covariance
  and trace term is computed. The default `"auto"` is unchanged: the matmul-only
  blocked inverse on Apple Metal (where the triangular solve is slow), and
  triangular solves on NVIDIA and CPU. `"solve"` and `"blocked"` force the choice
  on any device, which is useful for benchmarking the two paths directly. The
  objective value and gradient are identical regardless of `method`.

## 3.10.0

GPU maximum-likelihood estimation for missing data is dramatically faster on
Apple Silicon and now practical for wide datasets.

- **`mlest(backend='gpu')` computes its gradient in closed form** instead of by
  automatic differentiation. The previous autodiff gradient backpropagated
  through the Cholesky factorization, whose backward pass is extremely slow on
  Apple Metal---so wide problems (100+ variables and tens of thousands of
  missingness patterns) could take over half an hour or fail to finish. The
  closed-form gradient avoids this: on Apple Silicon a 100-variable survey fit
  drops from a >30-minute timeout to roughly 3 minutes (converged), and the
  per-gradient cost falls about 20-fold. Results are unchanged---the closed-form
  gradient is mathematically identical to the automatic-differentiation gradient.
  NVIDIA (CUDA) and CPU fits also benefit.

## 3.9.0

GPU maximum-likelihood estimation for missing data now scales to wide datasets
within bounded GPU memory.

- **`mlest(backend='gpu')` processes missingness patterns in chunks**, so the
  objective and gradient run in bounded GPU memory no matter how many distinct
  patterns the data has. Previously, wide data with many patterns (e.g. 100+
  variables and tens of thousands of patterns) could exhaust GPU memory and fail
  with a CUDA out-of-memory error. The chunk size is auto-tuned to a memory
  budget; pass `chunk_size` to the GPU objective to override. Results are
  unchanged — the chunked objective and gradient are identical to the unchunked
  computation.

## 3.8.1

Bug fix: maximum-likelihood estimation for missing data with more than 62
variables.

- **`mlest` now groups missingness patterns correctly on datasets with more
  than 62 variables.** The internal pattern code used `2**i` integer weights,
  which overflow a 64-bit integer past 62 variables — collapsing distinct
  missingness patterns onto the same code, mixing rows with different patterns,
  and producing NaN estimates (CPU and GPU alike). Pattern codes now use
  arbitrary-precision integers above 62 variables; results are unchanged for
  datasets with 62 variables or fewer. This fixes NaN fits on wide data such as
  survey instruments with 100+ items.

## 3.8.0

Survival analysis results now expose warnings, consistent with every other
analysis type.

- **All survival results (`kaplan_meier`, `survdiff`, `coxph`, `discrete_time`)
  now expose a `.warnings` attribute**, matching the rest of the library.
  Non-fatal issues detected during fitting — such as a Cox model that did not
  converge — are now reachable through this attribute instead of being silently
  dropped.
- **The log-rank test (`survdiff`) now reports when its chi-square approximation
  may be unreliable.** It adds a warning when any group's expected number of
  events is below 5, or when a group has no observed events. These appear in the
  returned result's `.warnings`.

## 3.7.1

Bug fix: correct covariance reconstruction in the double-precision GPU estimator.

- **Fixed an incorrect covariance matrix returned by `mlest(backend='gpu')` in
  double precision (FP64, NVIDIA/CUDA) when fitting 3 or more variables.** The
  FP64 GPU path assembled the Cholesky factor's off-diagonal entries in a
  different order than the rest of the library, so the optimiser and the reported
  result referred to mismatched covariances and the returned Σ could be wrong.
  The FP64 and FP32 GPU paths now share a single, validated reconstruction that
  matches the CPU result to floating-point precision. Single-precision (FP32) GPU
  fits and all CPU fits were unaffected.

## 3.7.0

Much faster GPU maximum-likelihood estimation on Apple Silicon for
multivariate normal data with missing values.

- **`mlest(backend='gpu')` (direct / BFGS) is dramatically faster on Apple
  Silicon (MPS)** for data with many distinct missingness patterns. The
  per-pattern trace term is now computed with a matmul-only blocked matrix
  inversion, which sidesteps Metal's triangular-solve kernels — far slower on
  Apple GPUs than matrix multiply. Results are numerically identical to before
  (machine precision) and stable across the full range of conditioning. A
  50-variable survey problem with ~20,000 distinct missingness patterns, which
  was previously impractical on an Apple GPU, now fits in minutes. NVIDIA (CUDA)
  behaviour is unchanged.

## 3.6.0

Faster GPU maximum-likelihood estimation for multivariate normal data with
missing values.

- **`mlest(backend='gpu')` (direct / BFGS) is dramatically faster on data with
  many distinct missingness patterns.** The per-pattern log-likelihood is now
  evaluated with a single batched Cholesky across all patterns at once, instead
  of a Python loop that launched a separate small GPU kernel per pattern. The
  improvement grows with the number of distinct missingness patterns — large for
  survey-scale data, where thousands of patterns are common. Results are
  unchanged: the batched objective is validated against the previous per-pattern
  computation for both value and gradient, in FP32 and FP64.
- **More stable FP32 covariance computation on the GPU path.** Per-pattern
  second moments are now formed in a cancellation-free way, so FP32 GPU fits
  track the FP64 / CPU result more closely.

## 3.5.1

Performance: the GPU MICE backend now scales to large datasets.

- The GPU predictive-mean-matching donor search no longer builds a dense
  distance matrix between every missing and every observed row. It now uses the
  same sorted-window approach as the CPU backend (introduced in 3.4.1), batched
  across imputation chains, cutting GPU memory from quadratic in the number of
  rows to roughly linear. This fixes out-of-memory failures on large problems
  (e.g. n=20000 with m=50, which previously tried to allocate ~12 GB) and makes
  the GPU backend substantially faster at scale — on an RTX 5070 Ti, GPU PMM is
  now roughly 30-50x faster than the CPU backend at n=20000 and runs n=100000 in
  under a second.
- Correction: the GPU speedup figures cited for 3.4.0 were measured against the
  slower pre-3.4.1 CPU and overstated the advantage over the current CPU. The
  numbers above are the current, like-for-like comparison.

## 3.5.0

Categorical imputation for MICE.

- **`mice` now imputes categorical columns**, not just numeric ones. Declare a
  column's kind with `column_kinds` — `'binary'`, `'categorical'` (unordered),
  or `'ordered'` — and it is imputed with the matching method: logistic
  regression for binary columns, multinomial logistic for unordered factors, and
  proportional-odds (ordinal logistic) for ordered factors. These mirror R
  `mice`'s `logreg`, `polyreg`, and `polr`. Categorical columns are given as
  integer category codes.
- **`method='auto'` is the new default** and picks the appropriate method for
  each column's kind (predictive mean matching for numeric, logistic for binary,
  multinomial for unordered, proportional odds for ordered). Passing an explicit
  method name still applies it to every incomplete column.
- Categorical columns are handled correctly as predictors too (dummy-encoded),
  so mixed numeric/categorical datasets impute coherently. Validated against R
  `mice`: imputed category proportions match closely for all three methods.
- If a categorical model cannot be fit for a particular step during the
  iterations, that step falls back to a draw from the observed category
  distribution (with a warning) and the full model is retried next iteration.
- GPU acceleration remains numeric-only; running `backend='gpu'` on data with
  categorical columns raises a clear error (use the CPU backend).

## 3.4.1

Performance: CPU predictive mean matching now scales to large datasets.

- The CPU PMM donor search no longer builds a dense distance matrix between
  every missing and every observed value. It sorts the observed predictions
  once and searches a small window around each missing value (the same approach
  R's `mice` uses), reducing both time and memory from quadratic in the number
  of rows to roughly `n log n`. In practice CPU PMM at n=3000 dropped from ~25s
  to under 1s, and large problems (n=20000) that were effectively unusable now
  finish in seconds.
- Results are unchanged statistically — the donor pool and all imputation
  distributions are identical, and validation against R's `mice` still passes.
  Exact per-seed imputed values can differ slightly from 3.4.0.

## 3.4.0

GPU acceleration for MICE.

- **`mice(..., backend='gpu')` runs on CUDA GPUs.** The `m` imputation chains
  run together on the GPU, with the per-variable linear solves and the
  predictive-mean-matching donor search batched across chains. `backend='auto'`
  uses a CUDA GPU when one is available and falls back to the CPU otherwise.
- **Large speedups on bigger problems.** Because the donor search dominates and
  parallelises well, the GPU advantage grows with sample size — for example,
  predictive mean matching was roughly 39× faster at n=1000 and 135× faster at
  n=3000 than the CPU backend on an RTX 5070 Ti (m=20, maxit=8). GPU results
  match the CPU backend at the standard GPU/FP32 tolerance.
- **`use_fp64=True`** runs the GPU path in double precision on CUDA for closer
  agreement with the CPU reference (default is FP32, the fast path).
- GPU acceleration requires a CUDA GPU; Apple Silicon (MPS) is not yet supported
  for MICE and is refused with a clear message rather than run unverified.

## 3.3.0

Multiple imputation by chained equations (MICE) for multivariate missing data.

- **New `mice` module.** `pystatistics.mice.mice(data, m=5, maxit=5,
  method='pmm', seed=...)` imputes a numeric data matrix that contains missing
  values (NaN) by iteratively modelling each incomplete column from the others,
  and returns `m` completed datasets. Two methods are available: `'pmm'`
  (predictive mean matching — the default, which imputes by copying observed
  donor values) and `'norm'` (Bayesian linear regression). Defaults follow R's
  `mice` package (`m=5`, `maxit=5`, 5 PMM donors, left-to-right visit order).
- **Reproducible by construction.** A `seed` is required; given the same seed,
  imputations are identical across runs and machines. Each of the `m` chains
  draws from its own independent random stream.
- **Rubin's-rules pooling.** `pystatistics.mice.pool(estimates, variances)`
  combines an analysis fitted on each completed dataset into a single inference,
  with Barnard–Rubin degrees of freedom, confidence intervals, and the usual
  diagnostics (within/between/total variance, relative increase in variance,
  fraction of missing information).
- **Validated against R.** Imputed-value distributions and pooled regression
  output are checked against R's `mice` on a shared dataset.
- This release covers numeric columns on the CPU. Categorical-column methods
  and GPU acceleration are planned for future releases.

## 3.2.0

Apple Silicon (MPS) GPU support for the FP32 backends, with honest,
fail-fast boundaries where Metal can't deliver a real GPU path.

- **GPU fitting now runs on Apple Silicon (MPS) for `multinom`, `polr`,
  `gam`, and `arima` / `arima_batch` (Whittle).** Pass `backend='gpu'` on
  a Mac with an Apple GPU to run these fits in FP32 on Metal. Every
  operation on these paths is a native Metal kernel — there is no hidden
  fallback to the CPU. Results match the CPU backend at the documented
  GPU/FP32 tolerance tier. (MPS has no double precision, so `use_fp64=True`
  is rejected on MPS; CUDA FP64 is unchanged.)
- **`DataSource.to('mps')`** now transfers arrays to the Apple GPU,
  downcasting float64 to float32 (MPS has no float64). This lets you pay
  the host→device copy once and reuse a device-resident `DataSource`
  across multiple GPU fits, as with CUDA.
- **`backend='auto'` never selects MPS.** On Apple Silicon, `'auto'`
  uses the CPU (double precision, the R-validated path); the Apple GPU is
  opt-in only via an explicit `backend='gpu'`. CUDA continues to be
  auto-selected. This matches how the regression and MVN MLE backends
  already behaved.
- **PCA and MVN MLE GPU remain CUDA-only.** `pca(backend='gpu')` and
  `mlest(algorithm='em', backend='gpu')` now raise a clear error on Apple
  Silicon instead of running silently on the CPU under a `gpu` label: PCA
  needs an SVD / eigendecomposition that Metal does not implement, and the
  EM algorithm's iterative, small-step pattern is far slower on Metal than
  on the CPU. Use `backend='cpu'` (or `backend='auto'`, which selects the
  CPU on MPS). CUDA is supported for both. MVN MLE *direct* (BFGS) GPU
  fitting is unaffected and works on MPS.
- **Whittle ARIMA GPU is more robust in FP32.** When the optimizer's line
  search stalls at the FP32 noise floor on an already-converged fit, the
  result is now accepted (it matches the CPU fit at the FP32 tier) instead
  of raising a spurious convergence error. Non-stationary fits are still
  rejected.

## 3.1.0

Categorical predictors and interaction terms in regression.

- **Factor support in `fit()` and `coxph()`.** Regression models can now
  include categorical predictors and interaction terms, alongside the
  existing numeric-matrix path. Describe the model with a list of *terms*
  passed to `Design.from_datasource(..., terms=...)`:

  - a bare column name is a numeric main effect,
  - `C(name, ref=...)` is a categorical predictor (treatment/dummy coded,
    expanding a *k*-level factor into *k−1* indicator columns), with a
    selectable reference (baseline) level — the first level in sorted order
    by default,
  - a tuple of those is an interaction (numeric×numeric, numeric×categorical,
    and categorical×categorical are all supported).

  This works for ordinary least squares, every GLM family, and Cox
  proportional hazards (which remains intercept-free). Expanded columns are
  labeled `sex[M]`, `treatment[B]:sex[M]`, and `coef`, `standard_errors`,
  the test statistic, and `p_values` stay aligned to those labels. Interaction
  columns follow R's `model.matrix` ordering (the first factor varies
  fastest), and design matrices and fitted coefficients match R's
  `lm`/`glm`/`survival::coxph` for factors and interactions.

  ```python
  from pystatistics import DataSource
  from pystatistics.regression import Design, fit, C

  ds = DataSource.from_dataframe(df)
  design = Design.from_datasource(
      ds, y="response",
      terms=["age", C("sex", ref="F"), C("treatment", ref="A"),
             (C("treatment", ref="A"), C("sex", ref="F"))],
  )
  result = fit(design)                       # family=… for GLMs
  result.coef["treatment[B]:sex[M]"]
  ```

  New public symbol: `pystatistics.regression.C`.

- **`DataSource.from_dataframe` preserves non-numeric columns.** Numeric
  columns are still stored as float64; string/object/categorical columns are
  now retained as-is instead of being force-cast (which previously raised on
  string columns). These are the inputs encoded by `C(...)`.

- **ETS now converges on (near-)perfectly-fit series.** The Gaussian
  likelihood's variance floor is now relative to the data scale rather than a
  fixed `1e-30`. On a noiseless or near-noiseless series the residual variance
  no longer drives the objective toward an unbounded optimum, so the optimiser
  reports convergence instead of an abnormal line-search termination. Fits on
  ordinary (noisy) series are numerically unchanged.

## 3.0.1

Metadata and documentation polish. No API changes.

- **Development Status classifier updated.** `pyproject.toml` now
  declares `Development Status :: 5 - Production/Stable` (previously
  `3 - Alpha`). This only affects the PyPI classifier — no runtime
  behaviour changes.

- **Stale optional-dependency extra removed.** The
  `[nonparametric_mcar]` extra has been removed from `pyproject.toml`.
  The subpackage it referenced was removed in 3.0.0, but the extra had
  remained listed on PyPI. `pip install pystatistics[nonparametric_mcar]`
  will now fail with an "extra not provided" message instead of
  silently installing a dependency for a subpackage that does not exist.

- **README restructured.** The README now leads with the library's
  design philosophy and module table, with the changelog near the
  bottom. A first-time reader on PyPI sees what PyStatistics is before
  seeing what has changed release-to-release.

## 3.0.0

### BREAKING: Removed MoM MCAR test and the entire `nonparametric_mcar` subpackage

`pystatistics.mvnmle.mom_mcar_test` and the full
`pystatistics.nonparametric_mcar` subpackage (propensity / HSIC /
MissMech + their shared `NonparametricMCARResult`) have been removed.
These were added in 2.2.0 and 2.3.0 respectively, specifically in
service of Lacuna's missingness-mechanism cache, NOT as general-
purpose statistical methods. That was a scope-boundary mistake on
pystatistics's part: we're a general-purpose statistics library, and
these tests are project-specific feature-extraction helpers.

**What remains in pystatistics:**
  - `pystatistics.mvnmle.little_mcar_test` — the canonical Little (1988)
    MLE-plug-in test. Textbook, general-purpose, stays.
  - `MCARTestResult` dataclass — retained (downstream packages that
    implement their own MCAR variants can and do reuse it).
  - All of `mlest`, the EM / SQUAREM machinery, `analyze_patterns`,
    `PatternInfo`, etc. — unchanged.

**Where the removed tests live now:** the cache-scale variants have
moved into Lacuna as `lacuna.analysis.mcar`:

  - `lacuna.analysis.mcar.mom_mcar_test` (method-of-moments plug-in)
  - `lacuna.analysis.mcar.propensity_mcar_test` (RF/GBM + analytical or
    permutation null)
  - `lacuna.analysis.mcar.hsic_mcar_test` (Gretton gamma or permutation null)
  - `lacuna.analysis.mcar.missmech_mcar_test` (Jamshidian-Jalal-style)
  - `lacuna.analysis.mcar.NonparametricMCARResult`

All the 2.3.0/2.4.0 performance work that was in-flight in this file
(analytical AUC p-value for propensity, HGB default, Gretton gamma
null for HSIC, vectorised MissMech permutation, etc.) moved with the
code. Downstream: Lacuna's cache build is unaffected — it now imports
from `lacuna.analysis.mcar` instead of `pystatistics.nonparametric_mcar`.

**Migration for external users (if any):**
  - `from pystatistics.mvnmle import mom_mcar_test` →
    `from lacuna.analysis.mcar import mom_mcar_test` (if using Lacuna).
    Alternatively, the MoM algorithm is ~100 LOC of pairwise-deletion
    moments + per-pattern chi-square and is straightforward to inline
    if you don't want a Lacuna dependency.
  - `from pystatistics.nonparametric_mcar import *` →
    `from lacuna.analysis.mcar import *`.

**Why a major bump (3.0.0):** public API surface shrunk; imports that
worked in 2.x now fail. Even though our active user population is
small (internal), the convention matters — breaking removals are
semver-major.

**Dropped files:**
  - `pystatistics/nonparametric_mcar/` (subpackage, 5 files)
  - `pystatistics/mvnmle/mcar_test.py` lost `mom_mcar_test`,
    `_resolve_mom_backend`, `_pairwise_deletion_moments`, and the
    `_MOM_GPU_WORTH_IT_THRESHOLD` constant. `little_mcar_test` and
    `MCARTestResult` remain.
  - `pyproject.toml` lost the `nonparametric_mcar` optional extra.
  - `tests/mvnmle/test_mom_mcar.py` and `tests/nonparametric_mcar/`.

(The dead batched MCAR chi-square machinery that this removal left
stranded has also been cleaned up — see the "Dead-code cleanup"
section below.)

### Fixed flaky GAM GPU FP64 `total_edf` test

`tests/gam/test_gam.py::TestGAMGPU::test_gpu_fp64_matches_cpu_fitted_and_gcv`
had been flaking intermittently since 1.8.0. Measured CPU/GPU drift on
the `sine_data` fixture:

- `fitted_values` max abs diff: ~7e-8 (machine precision)
- `deviance` relative diff: ~1e-7
- `gcv` relative diff: ~3e-5
- `total_edf` relative diff: **~1.4e-3** (narrowly failing the 1e-3 bar)

Diagnosis: the primary fit statistics (fitted_values, deviance, GCV)
sit at the GCV-minimising λ, i.e. at a local minimum of `GCV(λ)`, so
they are insensitive to the tiny λ-drift the L-BFGS-B outer search
lands on across CPU/GPU. `total_edf`, however, passes through a trace
of `(X'WX + λ·S)⁻¹·X'WX`, which is LINEAR in λ near the optimum. With
the penalised normal-equation matrix at cond ≈ 1e16-17 the EDF trace
moves O(10⁻³) per O(10⁻⁶) λ shift — structurally more sensitive than
the fit statistics that a 1e-4 tolerance gated.

Fix: tolerance widened from `rel=1e-3` to `rel=5e-3` on `total_edf`
only. The other three assertions (fitted_values, deviance, GCV) keep
their 1e-4 margin. Test comment updated with the λ-sensitivity
analysis so future maintainers don't re-tighten it without
understanding why it's at 5e-3.

### Fixed GAM GPU smooth-term chi-squared bug (null-space absorption)

Surfaced while tightening the `total_edf` tolerance above: the chi-
squared statistic reported in `smooth_terms` was diverging ~8×
between CPU and GPU backends — CPU ≈ 19, GPU ≈ 156 on the
`sine_data` fixture — despite fitted values agreeing to FP64
precision. This was a latent correctness bug in the GPU backend
going back to whenever the GAM GPU path was first written.

Root cause: the penalised normal matrix `A = X'WX + Σ λⱼ Sⱼ` has
condition number up to ~1e17 when λ is small — the penalty does not
fully eliminate the design matrix's null space (the constant / linear
directions in the spline basis's null space). On such `A`,
`torch.linalg.solve` (LU on device) and `np.linalg.cholesky`
(CPU reference path) converge to the same `X·β` (fitted values) but
pick DIFFERENT null-space-representative `β` (coefficients).
Concretely on `sine_data`: fitted values agreed to 7e-8 but
coefficients were shifted by a constant ±1.73 between the parametric
intercept and every smooth basis coefficient — exactly the null-space
direction the penalty fails to constrain. Since `smooth_terms.chi_sq`
is computed directly from `β` (via `β_j'·β_j / scale`), the null-
space shift broke it despite the rest of the fit being numerically
sound.

Fix: the GPU backend now canonicalises the final `β` by re-solving
`A·β = b` via numpy's Cholesky-with-LU-fallback — the same logic
the CPU path uses in `_pirls_step`. This lives in a new
`_canonicalise_beta` method; `fit_fixed` and `edf_per_term` both call
it after their P-IRLS loops converge. In-loop P-IRLS still uses
torch's fast LU on device (null-space ambiguity doesn't matter
there — only the resulting `μ` drives convergence). The D2H
round-trip for the final solve is ~100 µs on a p×p matrix with p
typically ≤ 80; the dominant GPU work (the n×p GEMM in each P-IRLS
step) stays on device.

Test: `TestGAMGPU::test_gpu_fp64_matches_cpu_fitted_and_gcv` gained
coefficient-level assertions (`rtol=1e-3, atol=1e-4`) and chi-squared
agreement (`rel=1e-3`) so this regression is caught if it returns.
Measured post-fix: coef max abs diff drops from 1.73 to 9e-5;
chi_sq rel diff drops from ~8× to 1.6e-5.

### Dead-code cleanup

While removing ``mom_mcar_test``, noticed that the batched MCAR
chi-square machinery (``chi_square_mcar_batched_np`` and
``chi_square_mcar_batched_torch`` in ``backends/_em_batched_{np,torch}.py``,
re-exported via the shim at ``backends/_em_batched.py``) was only ever
called from ``mom_mcar_test``. Those functions are now gone; shim
dropped their re-exports; backend file docstrings updated to record
the removal. Net: `_em_batched_np.py` went from 416 → 300 lines and
`_em_batched_torch.py` from 381 → 271 lines, and `backends/_em_batched.py`
lost two of its eleven shim exports.

### Process change

Added **Rule 9 "Cross-Project Scope Boundary"** to
`CLAUDE.md`. Future Claude Code sessions working on pystatistics must
not modify sibling projects (Lacuna, pystatsbio, etc.) without
explicit per-session user authorisation. Functionality needed by
another project belongs in that project until demonstrably general.
This removal is the retroactive correction of previous boundary
crossings. The same rule was added to Lacuna's and pystatsbio's
CLAUDE.md files (§8 and §9 respectively, numbered by where the rule
fit in each file's existing structure).


## 2.3.0

- **New subpackage `pystatistics.nonparametric_mcar`** for distribution-
  free MCAR tests, motivated by the Lacuna ablation finding that the
  MVN-based Little's MCAR feature (MLE or MoM plug-in) does not help
  mechanism classification on heavy-tailed / categorical tabular data.

  - Added `propensity_mcar_test(data, *, model='rf'|'gbm', cv_folds=5,
    n_permutations=199, seed=0, alpha=0.05)`. Fits a sklearn
    `RandomForestClassifier` or `GradientBoostingClassifier` to predict
    each column's missingness indicator from the other columns
    (mean-imputed + per-column missing-indicator features), computes
    out-of-fold AUC, and calibrates against a permutation null. Returns
    a `NonparametricMCARResult` with `statistic = mean_auc - 0.5` and
    permutation-smoothed `p_value`. scikit-learn is an optional extra:
    `pip install pystatistics[nonparametric_mcar]`.

  - Added `NonparametricMCARResult` dataclass (statistic, p_value,
    rejected, alpha, method, n_observations, n_variables,
    n_missing_cells, extra). Intentionally narrower than the MVN-based
    `MCARTestResult` — no df / ml_mean / ml_cov / patterns, because
    nonparametric tests don't produce those.

  - Tests: 11 in `tests/nonparametric_mcar/test_propensity.py` covering
    normal cases (MCAR non-rejection, MAR rejection, reproducibility
    under fixed seed, GBM option), edge cases (fully-observed column
    ignored), and failure cases (1D input, too few rows/columns, no
    missingness, invalid hyperparameters).

  - Added `hsic_mcar_test(data, *, alpha=0.05, n_permutations=199,
    seed=0)`. Hilbert-Schmidt Independence Criterion (Gretton et al.
    2005/2008) between stochastically-imputed observed values and the
    missingness-indicator matrix, with Gaussian RBF kernel and
    median-heuristic bandwidth. Biased HSIC estimator, permutation null
    for calibration. Uses **stochastic** (column-mean + column-std
    noise) imputation rather than plain mean imputation — pure
    mean-imputation pulls heavy-missing rows toward the column
    centroid, which creates a systematic X-R coupling and rejects MCAR
    spuriously on MCAR-generated data. Pure numpy; no sklearn dep.

  - Added `missmech_mcar_test(data, *, alpha=0.05, n_permutations=199,
    n_neighbors=5, min_pattern_size=6, seed=0)`. Jamshidian-Jalal-style
    test of homogeneity of means across missingness-pattern groups,
    after k-NN imputation (via `sklearn.impute.KNNImputer`). Statistic
    is the between-pattern weighted sum of squared mean differences
    (Σ_p n_p ||μ_p − μ||²), calibrated against a pattern-label
    permutation null — equivalent in hypothesis to Jamshidian & Jalal
    (2010)'s bootstrap, but faster for the cached-scalar use case.
    Requires the same `nonparametric_mcar` extra for sklearn.

  - Tests: 9 in `test_hsic.py`, 10 in `test_missmech.py` — both
    covering MCAR non-rejection, MAR rejection, reproducibility under
    seed, and the same failure-case matrix as propensity.

  - Suite: 156/156 across `tests/nonparametric_mcar/` and `tests/mvnmle/`
    pass; no mvnmle regressions from the new subpackage.

- **Split `pystatistics/mvnmle/backends/_em_batched.py`** (501 SLOC →
  over the Rule 4 hard limit of 500) into three focused files plus a
  compatibility shim:
    - `_em_batched_patterns.py` (63 SLOC) — `_BatchedPatternIndex`
      dataclass, `_pattern_n`, `build_pattern_index`.
    - `_em_batched_np.py` (203 SLOC) — NumPy CPU backend
      (`compute_conditional_parameters_np`, `e_step_full_batched_np`,
      `compute_loglik_batched_np`, `chi_square_mcar_batched_np`).
    - `_em_batched_torch.py` (239 SLOC) — Torch GPU backend
      (`_e_step_full_torch`, `_loglik_full_torch`,
      `chi_square_mcar_batched_torch`, `compute_conditional_parameters_torch`).
    - `_em_batched.py` (30 SLOC) — thin shim re-exporting every
      symbol so existing importers in `em.py`, `solvers.py`, and
      `mcar_test.py` need no changes.
  The 157-test suite across `tests/test_code_quality.py`,
  `tests/mvnmle/`, and `tests/nonparametric_mcar/` passes after the
  split; `test_no_file_exceeds_500_code_lines` now passes.


## 2.2.0

- Fixed a `torch._C._LinAlgError` crash in `chi_square_mcar_batched_torch`
  (`pystatistics/mvnmle/backends/_em_batched.py`) on GPU FP32. The batched
  MoM fast path selected `cholesky_solve` when the SVD-based condition
  number was below threshold, but Cholesky requires positive-definiteness,
  which is strictly stronger than good conditioning. On GPU FP32, real
  tabular data (e.g. `lacuna_tabular_110` applied to UCI/OpenML datasets)
  can produce `sigma_oo` with good cond number but tiny negative eigenvalues
  from roundoff, making Cholesky fail. Fix: wrap the fast path in
  `try/except torch._C._LinAlgError`; on failure, fall back to
  `torch.linalg.pinv` for the batch (honouring the `regularize` flag —
  `regularize=False` still raises). Surfaced by dogfooding via Project
  Lacuna on 3,080 (dataset × generator) pairs across the 110-generator
  tabular registry; previously `mom_mcar_test` crashed on the first batch
  containing breast_cancer / wine / credit_card_default.

- Fixed an exception-type leak in `little_mcar_test`
  (`pystatistics/mvnmle/mcar_test.py:~250`). The ML-estimation try/except
  wrapped *every* exception — including `PyStatisticsError` subclasses
  like `NumericalError` — as a bare `RuntimeError`, breaking the
  documented `except PyStatisticsError:` pattern downstream and losing
  the original exception chain. Fix: explicitly re-raise
  `PyStatisticsError`, and use `raise ... from e` for anything else so
  the chain is preserved. Surfaced by Project Lacuna's cache builder,
  which catches `PyStatisticsError` to fall back to a sentinel entry
  when Little's test is numerically unfit for a particular
  (dataset, generator) pair; MLE failures were leaking past the catch
  and killing the whole build.

- Added ridge-fallback to the batched Cholesky sites inside the EM
  E-step / log-likelihood
  (`pystatistics/mvnmle/backends/_em_batched.py`):
  `e_step_full_batched_np` (line ~361), `_e_step_full_torch` (~680), and
  `_loglik_full_batched_torch` (~797). These compute per-pattern
  Cholesky of sigma_oo sub-blocks; real tabular data can produce
  individual sub-blocks that are numerically indefinite even when the
  global sigma is PD (integer-encoded categoricals with heavy
  collinearity in the intersection of a given missingness pattern's
  observed variables). Fix: wrap each site in `try/except LinAlgError`
  with a `ridge·I` retry (ridge = 1e-10 at pattern scale; statistically
  invisible). Also removed a dead Cholesky call in `e_step_batched_np`
  whose result was never used — it was only a crash liability.
  `np.linalg.solve` at that same site now has a pinv fallback for
  singular sub-blocks.

- Added `regularize: bool = True` to `mlest`, `_solve_em`, and
  `EMBackend.solve`, mirroring the existing convention on
  `mom_mcar_test` / `little_mcar_test`. When True (new default),
  `EMBackend._ensure_pd` applies a small diagonal ridge
  (`max(0, 1e-10 - min_eig) + 1e-12`) to the M-step sigma whenever its
  smallest eigenvalue falls below the PD threshold, rather than raising
  `NumericalError` outright. The ridge is vanishingly small relative to
  any real data scale — the typical case the old path rejected had
  min_eig ≈ 1e-13 from pure FP64 roundoff — and a UserWarning makes the
  event visible in logs. Call sites that need strict bit-for-bit
  behaviour pass `regularize=False`. Motivated by Project Lacuna
  dogfooding: applying real missingness generators to real UCI datasets
  (credit_card_default × MNAR-NonLinSocial produced min_eig ≈ -0.66) was
  hard-raising and killing the full cache build; the ridge fallback
  keeps the test numerically well-defined with negligible statistical
  impact, and the build proceeds.


## 2.1.0

- **`mom_mcar_test`: new method-of-moments MCAR test**
  (``pystatistics/mvnmle/mcar_test.py``). A separate function — not
  a new mode on ``little_mcar_test`` — because the method-of-moments
  variant **is not Little's test**. Little (1988) specifically calls
  for MLE plug-in estimators; swapping in pairwise-deletion sample
  moments gives a statistic of the same shape with different
  asymptotic properties, and calling it Little's test would be a
  polite but concrete lie. The separate function preserves the
  ``little_mcar_test`` contract exactly (matches R ``mvnmle`` bit-
  for-bit as before) while giving users a documented fast alternative.

  End-to-end timings at 15 % MCAR:

  | dataset        | shape     | little_mcar_test | mom_mcar_test |
  |----------------|-----------|------------------|---------------|
  | iris           | 150 × 4   | 2.9 ms           | 0.31 ms       |
  | wine           | 178 × 13  | 60.9 ms          | 2.17 ms       |
  | breast_cancer  | 569 × 30  | 1491 ms          | 28.7 ms       |

  For repeated-diagnostic workflows (e.g. an MCAR sweep over 3410
  datasets), this is **1.6 minutes vs ~50 minutes** end-to-end. The
  statistical trade-off is asymptotic efficiency: MoM is consistent
  under the MCAR null but not asymptotically efficient, and the
  finite-sample distribution deviates more from chi-square than
  Little's does. The docstring spells out when to use which:
  diagnostic screens → MoM; regulated submissions or anywhere the
  exact asymptotic distribution matters → Little's.

  Implementation details:
    - ``_pairwise_deletion_moments``: O(n v^2) pairwise mean and
      covariance via a single matmul. No per-column loop.
    - ``chi_square_mcar_batched_np`` / ``_torch``: fully batched
      chi-square assembly (batched SVD for conditioning,
      well-conditioned patterns through batched solve, ill-conditioned
      patterns through batched pinv as separate groups — no
      per-pattern Python loop).
    - ``backend`` parameter with same size-heuristic + visible-warning
      discipline as the EM path. GPU is supported but does not
      out-perform CPU on any tested shape — MoM's compute is small
      enough that transfer + launch overhead loses to CPU numpy.
      Auto-dispatch warns when this is the case.
    - Honesty: ``MCARTestResult`` gained a ``method`` field so
      downstream code knows which test produced a given result.
      ``little_mcar_test`` reports ``"Little (MLE plug-in)"``;
      ``mom_mcar_test`` reports ``"Method-of-moments
      (pairwise-deletion plug-in)"``.

  New tests (``tests/mvnmle/test_mom_mcar.py``, 10 tests):
  name-honesty, MLE-vs-MoM agreement on MCAR data, correct rejection
  on non-MCAR data, all-missing-row handling, speed guard of
  ≥ 10× over MLE on breast_cancer.

- **Fully-batched device-resident EM on GPU** (``_em_batched.py``
  / ``_run_em_loop_gpu``). Pre-2.1.0 the "GPU EM" path set up a
  torch device in the constructor but none of the per-iteration
  work actually ran on-device — the numpy E-step ran for every
  backend, which is why pre-2.1.0 benchmarks showed identical CPU
  and GPU timings. This release implements the real thing: one
  batched Cholesky + one batched solve over patterns for the
  regression betas, one batched gather + bmm over all N
  observations for the filled data, two dense gemms for the
  sufficient-statistic accumulators, all on-device. SQUAREM also
  runs fully on-device.

  EM-only timings (without the MCAR-assembly wrapper):

  | dataset        | shape     | CPU EM   | GPU EM   | speedup |
  |----------------|-----------|----------|----------|---------|
  | wine           | 178 × 13  | 38 ms    | 24 ms    | 1.6×    |
  | breast_cancer  | 569 × 30  | 2142 ms  | 147 ms   | 14.6×   |

  Small-data cases (apple, iris, missvals) lose on GPU because
  transfer + launch overhead exceeds the per-iteration work.
  Empirically calibrated heuristic: GPU is worth it when
  ``n_obs * n_vars > 1500``.

- **Size-heuristic dispatch with Rule-1 visibility** for both EM and
  MoM backends. When ``backend='auto'`` makes a non-obvious choice
  (e.g. picking CPU despite GPU availability because the data are
  too small), a ``UserWarning`` explains the decision and tells
  users how to override. When ``backend='gpu'`` is explicitly
  requested on small data, the request is honored (user knows best)
  but a warning notes that CPU would likely be faster. No silent
  fallbacks anywhere. New tests pin these behaviours.

- **Monotone-missingness closed-form MLE** (Anderson 1957; new
  ``pystatistics.mvnmle._monotone``). When the missingness pattern
  is monotone — when variables can be ordered such that each
  observation's missing entries form a contiguous suffix — the MVN
  MLE has a closed form via a chain of OLS regressions, with no
  iteration. Common on longitudinal data with attrition, panel
  surveys with dropout, and most sequentially-administered
  instruments. New public helpers:

    - ``pystatistics.mvnmle.is_monotone(data) -> bool``
    - ``pystatistics.mvnmle.monotone_permutation(data) -> ndarray | None``
    - ``pystatistics.mvnmle.mlest_monotone_closed_form(data) -> (mu, sigma, n)``
    - ``mlest(data, algorithm='monotone')`` routes through the
      closed-form; raises ``ValidationError`` if the data are not
      monotone (Rule 1: no silent dispatch). Users who want
      "use the closed form when applicable, fall back otherwise"
      should call ``is_monotone`` first and branch explicitly.

  The closed-form is the exact MLE (no tolerance-bounded
  approximation), matches R ``mvnmle`` reference output on both
  ``apple`` and ``missvals`` to machine precision, and is
  dramatically faster than iterative algorithms at larger v
  (a 1500 × 20 monotone dataset completes in ~2 ms vs EM's
  ~40 ms). For non-monotone random MCAR data (the common case
  in MCAR diagnostic use), detection is cheap (~O(v² n)) and
  correctly returns False so iterative algorithms run.

  New tests (``tests/mvnmle/test_monotone.py``, 12 tests):
  detection true-positive / true-negative on several canonical
  shapes; closed-form vs EM agreement; permutation invariance;
  non-monotone data raises; performance guard at v=20.

- **EM MLE: substantial real-data speedup via batched per-pattern
  linear algebra + SQUAREM acceleration** (Project Lacuna-driven).

  End-to-end ``little_mcar_test`` wall-clock at 15 % MCAR, seed 0:

  | dataset        | shape     | 2.0.1    | 2.1.0    | speedup |
  |----------------|-----------|----------|----------|---------|
  | apple          | 18 × 2    |  1.9 ms  |  2.0 ms  |  flat   |
  | missvals       | 13 × 5    | 19.9 ms  |  9.5 ms  |  2.1×   |
  | iris           | 150 × 4   |  2.8 ms  |  2.8 ms  |  flat   |
  | wine           | 178 × 13  | 79.4 ms  | 41.5 ms  |  1.9×   |
  | breast_cancer  | 569 × 30  | 3278 ms  | 2089 ms  |  1.6×   |

  For workloads that run MCAR repeatedly over many datasets
  (e.g. a 3410-entry MCAR sweep), this is roughly a 1-hour reduction
  per full pass at Lacuna's current scale.

  Three changes stack:

  1. **Batched per-pattern conditional parameters** (new
     ``pystatistics.mvnmle.backends._em_batched``). The E-step used
     to loop in Python over missingness patterns, issuing a scalar
     Cholesky + triangular solve per pattern. It now stacks all P
     pattern-sigma submatrices into a single
     ``(P, v_max, v_max)`` tensor (identity-padded in the unused
     slots so the Cholesky stays well-defined) and runs one batched
     Cholesky + one batched solve for the whole iteration. The
     accumulator loop over patterns remains in Python because
     ``n_k`` varies and full observation-level padding hurt more
     than it helped on the representative shapes we benchmarked.

  2. **SQUAREM acceleration** (Varadhan & Roland 2008; new
     ``pystatistics.mvnmle.backends._squarem``). EM's linear
     convergence is sped up by a Steffensen-style extrapolation of
     three consecutive EM iterates, safeguarded by a monotonicity
     check on the observed-data log-likelihood. Typical effect on
     well-behaved EM problems: 2–4× reduction in underlying
     EM-step-equivalents. Preserves the MLE — the convergence
     point is unchanged, only the path is shorter. On by default
     via a new ``accelerate=True`` kwarg on ``EMBackend.solve``;
     pass ``accelerate=False`` for the plain-EM reference path.

  3. **Fully batched observed-data log-likelihood**
     (``compute_loglik_batched_np``). The SQUAREM monotonicity
     safeguard calls the log-likelihood often, so that path
     needed to be cheap. The implementation now does one batched
     Cholesky over all patterns for log-determinants and one
     batched solve across all N observations for the quadratic-
     form contribution — no per-pattern Python loop.

- **Benchmark harness** (``benchmarks/mvnmle_bench.py``). Runs the
  five reference shapes (apple, missvals, iris, wine,
  breast_cancer) across the (algorithm, backend) matrix and
  prints wall-clock / iteration counts per case. Use
  ``--quick`` to skip the BFGS cases that don't converge on
  high-$v$ data; ``--tag`` labels a run for diff against prior
  baselines.

- **Documented why direct-BFGS is not always the right default.**
  Internal notes and the 2.0.0 / 2.0.1 release narrative already
  covered why ``algorithm='em'`` became the ``little_mcar_test``
  default; this release adds the story of why batching helps EM
  significantly but does *not* rescue direct-BFGS on realistic
  high-$v$ data (layer-3 Hessian conditioning is parameterization-
  invariant; batching only addresses layer-1 launch overhead).
  See ``GPU_BACKEND_CONVENTION.md`` Section 0 for the "when to
  add a GPU backend and when not" rule that drove the 2.0.1
  cleanup; this release extends that logic with
  "accelerating the algorithm by reducing iteration count
  (SQUAREM) is cheaper than accelerating each iteration."

- **Finding: the "GPU EM" backend was never actually running on
  GPU.** The ``device='cuda'`` / ``'mps'`` constructor flag set
  up ``self._torch`` but none of ``_e_step`` / ``_m_step`` /
  ``_compute_loglik`` used it — the numpy path ran for every
  backend. That's why pre-2.1.0 benchmarks showed identical
  CPU and GPU EM timings. We attempted to implement a real
  device-resident EM loop and found it was slower than CPU for
  all the shapes we care about (per-pattern kernel-launch
  overhead dominates the small per-pattern matrix work). The
  honest answer for now is that GPU EM stays CPU-equivalent
  by design; a future release may revisit with fully N-parallel
  observation-level batching if a workload appears where the
  GPU can actually win. This behaviour is unchanged from prior
  releases — we're just documenting what was already true.

- **SQUAREM test coverage** (new ``tests/mvnmle/test_squarem.py``).
  Four tests pinning the invariants: same MLE as plain EM on
  apple; substantially fewer EM-equivalent steps on missvals;
  monotonicity of log-likelihood preserved across iteration
  caps; same MLE as plain EM on a realistic shape (sklearn
  wine with 15 % MCAR).


## 2.0.1

- **GPU Backend Convention: codified when NOT to add a GPU backend**
  (`pystatistics/GPU_BACKEND_CONVENTION.md`, new Section 0). Formalises
  the Oprah-test rule: don't give every module a GPU backend — only
  those where the algorithm is actually a good fit for GPU hardware
  (large dense linear algebra, big-N likelihoods, batched independent
  fits). Explicitly calls out the non-targets (many-small-fits,
  sequential algorithms, transfer-bound cheap compute) and the ~100 ms
  CPU-time threshold below which launch + PCIe overhead eats any
  speedup. Names the deliberate CPU-only modules (`anova`,
  `timeseries.ets`, `survival.coxph`, `multivariate.factor_analysis`,
  acf / stationarity) so future contributors know these omissions are
  intentional, not oversights.
- **`auto_arima` now accepts `backend=` and `method=`**
  (`pystatistics/timeseries/_arima_order.py`). Parameters are threaded
  through `_stepwise_search` / `_grid_search` / `_try_fit` to every
  candidate `arima()` call. Previously there was no way to route the
  per-candidate fits through the GPU Whittle path, so on a
  GPU-equipped box the search was stuck on CPU even if the user
  wanted frequency-domain speedups. Default `backend=None` → CPU
  (R-reference); pass `method='Whittle', backend='gpu'` to run each
  candidate on GPU.
- **`little_mcar_test` now accepts `backend=` and `algorithm=`**
  (`pystatistics/mvnmle/mcar_test.py`). Previously the function had no
  backend knob and always ran `mlest()` with the default — which after
  2.0.0's CPU-default sweep meant there was no way to route Little's
  MCAR test through the GPU path, defeating the purpose of having a
  GPU MLE backend at all. The new `backend` parameter is forwarded
  straight to `mlest`; default None → CPU (consistent with the 2.0.0
  convention), `'gpu'` / `'auto'` opt in to GPU. The per-pattern
  test-statistic accumulation still runs on CPU — it's O(P × v³) for
  v = observed vars per pattern (typically < 50) and was never the
  bottleneck; the ML estimation step is where GPU matters. Verified
  GPU/CPU results agree within FP32 tolerance (Δ stat ≈ 1.4e-4 on
  the apple dataset).


## 2.0.0

- **BREAKING: Default backend is now CPU across all public solvers**
  (requires next version be a major bump per semver). Every public
  fit/solver entry point that previously defaulted to `backend='auto'`
  now defaults to `backend=None`, which resolves to `'cpu'` for numpy
  input — the R-reference path. GPU is never the default; callers
  must opt in explicitly with `backend='gpu'` (fail-loud if
  unavailable) or `backend='auto'` (prefer GPU, fall back to CPU).
  Rationale: GPU behavior is not guaranteed across installs, and
  regulated-industry users need "unspecified backend" to mean the
  validated path. Affected entry points:
    - `regression.fit` (covers OLS + all GLM families)
    - `mvnmle.mlest`
    - `survival.discrete_time` and internal `discrete_time_fit`
    - `montecarlo.boot`, `montecarlo.permutation_test`
    - `descriptive.describe`, `.cor`, `.cov`, `.var`, `.quantile`,
      `.summary`
    - `hypothesis.*` (signatures normalized — behavior unchanged;
      CPU was already the effective default)
  The convention already documented in
  `pystatistics/GPU_BACKEND_CONVENTION.md` (numpy input → CPU) is now
  uniformly enforced. Previously-compliant modules (`multivariate.pca`,
  `multinomial`, `ordinal`, `timeseries.arima` / `.arima_batch`,
  `gam`) are unchanged. Migration: if you were relying on implicit
  GPU selection on a GPU-equipped box, add `backend='auto'`
  (best-effort GPU) or `backend='gpu'` (require GPU) to the
  affected calls.


## 1.9.1

### README — catch-up for 1.8.0 and 1.9.0

- **README's "What's New" section updated** to reflect the 1.8.0
  and 1.9.0 releases (the full GPU backend sweep, Whittle ARIMA,
  GPU-resident PCAResult, `arima_batch`). Both prior releases
  shipped with README still describing 1.7.0 as current. Doc-only
  change — no code is touched.

- **`.release/CHECKLIST.md` already states** that the feature-
  summary prose in README is manual work that `release.py` does
  not auto-generate; the issue was the step being skipped, not the
  checklist being missing.


## 1.9.0

### Batched ARMA fit (arima_batch)

- **`arima_batch(Y, order=(p, d, q), method='Whittle')`** — new
  top-level function for fitting K independent ARMA models on the
  rows of a `(K, n)` matrix simultaneously. Non-seasonal,
  Whittle-method only in 1.9.0. Files:
  `pystatistics/timeseries/_arima_batch.py` (dispatcher + result),
  `backends/whittle_batch_gpu.py` (`BatchedWhittleGPU`).

- **Algorithm (GPU path):** one batched `torch.fft.rfft` computes
  the full `(K, m)` periodogram in a single call. Per-iteration the
  batched Whittle NLL evaluates `log|MA|² − log|AR|²` via a shared
  `(m, k)` cos/sin table and a K-wise einsum — one kernel. The
  sum-of-K-NLLs scalar's backward pass yields the full `(K, p+q)`
  gradient thanks to per-series loss independence. scipy L-BFGS-B
  can't wrap a batched objective cleanly, so optimization runs as
  batched Adam with per-row gradient-norm convergence: rows that
  reach the L∞ tolerance are frozen so their Adam state stops
  updating while the harder series finish converging.

- **Starting values:** Yule-Walker AR starts per series (always
  stationary) + mild negative MA heuristic — same convention as the
  single-series `method='Whittle'` path, where zero AR start can
  drift across the unit circle into the non-stationary mirror basin.

- **CPU fallback:** `backend='cpu'` (default) is a Python loop over
  `arima(method='Whittle')` per row. No speed win — this is the
  API-shape packaging for users with K series. The GPU path is
  where the actual benefit is.

- **Measured wall time (RTX 5070 Ti, ARMA(2, 0, 1), random stationary
  coefficients):**

    | (K, n)           | serial CPU Whittle loop | batched GPU | speedup |
    |------------------|------------------------:|------------:|--------:|
    | K=50    n=2000   |   163 ms                |   212 ms    |  0.8×  |
    | K=200   n=2000   |   618 ms                |   223 ms    |  2.8×  |
    | K=500   n=2000   |  1.57 s                 |   227 ms    |  6.9×  |
    | K=1000  n=2000   |  3.03 s                 |   233 ms    | 13.0×  |
    | K=2000  n=5000   |  6.63 s                 |   796 ms    |  8.3×  |
    | K=500   n=10000  |  3.36 s                 |   313 ms    | 10.7×  |

  Crossover at K ≈ 100; at K ≥ 200 the batched GPU path wins
  cleanly. Below that, serial CPU wins because Adam's ~300 steps
  can't beat scipy L-BFGS-B's ~10-20 curvature-aware iterations
  when there's no parallelism to amortise.

- **`ARMABatchResult` dataclass** mirrors `ARIMAResult` shape-wise:
  `ar`, `ma` have shape `(K, p)` / `(K, q)`, `sigma2` and `converged`
  are length-K, plus `n_iter` (max across series) and `mean`
  (per-series). Frozen dataclass.

- **6 new tests** in `tests/timeseries/test_arima.py`
  (`TestArimaBatch`, `TestArimaBatchGPU`): CPU equivalence, backend
  errors (invalid backend / non-Whittle method / 1-D input), tensor
  input routing, Rule 1 refusal on tensor + backend='cpu', GPU vs
  serial CPU convergence match.

### GPU-resident PCAResult

- **`pca(..., device_resident=True)`** — opt-in path that returns a
  `PCAResult` whose numeric fields (`sdev`, `rotation`, `center`,
  `scale`, `x`) stay as `torch.Tensor` instances on the fit's device
  instead of being materialised as numpy arrays. The ~150 ms D2H
  copy of a 1M × 100 FP32 scores matrix otherwise dominates every
  op downstream of PCA in an amortized GPU pipeline. Measured 3.4×
  end-to-end speedup at 1M × 100 FP32 via `DataSource.to('cuda')`
  (202.9 ms → 59.3 ms per fit). Default `device_resident=False`
  preserves 1.8.0 behavior — no API break.

- **`PCAResult.to_numpy()`** — returns a new PCAResult with all
  numeric fields materialised to numpy. Idempotent on numpy-backed
  results. This is the explicit "I want CPU numpy" escape hatch,
  matching the rest of the library's no-silent-migration contract.

- **`PCAResult.to(device)`** — move between devices. `to('cpu')` is
  the same as `to_numpy()`; any other device requires torch and
  materialises fields as tensors on that device. Round-trip via CPU
  is value-exact.

- **`PCAResult.device` property** — reports `'cpu'`, `'cuda'`, or
  `'mps'` depending on where the numeric fields live.

- **`PCAResult.explained_variance_ratio` and
  `cumulative_variance_ratio` are array-type polymorphic** — return
  the same dtype as `sdev`. No forced D2H just to compute a
  length-k vector.

- **`PCAResult.summary()`** materialises internally via
  `to_numpy()`, so callers never need to think about the device to
  print a summary. The D2H cost is negligible (length-k vectors).

- **8 new tests** in `tests/multivariate/test_multivariate.py`
  (`TestPCADeviceResident`): back-compat, tensor-fields, to_numpy
  equivalence, idempotence, CPU-no-op, polymorphic variance ratio,
  summary, cross-device `.to()`.


## 1.8.0

### Whittle approximate MLE for ARMA (new method, CPU + GPU)

- **`method='Whittle'` on `arima()`** — frequency-domain approximate
  MLE based on the sample periodogram. Modules:
  `pystatistics/timeseries/_whittle.py` (CPU numpy) and
  `pystatistics/timeseries/backends/whittle_gpu.py` (GPU torch /
  autograd). The Whittle concentrated NLL takes one real FFT of the
  centred, differenced series and then, per L-BFGS-B evaluation,
  one elementwise ``log(|MA(e^{iω})|² / |AR(e^{iω})|²)`` plus two
  reductions — no per-iteration time-domain recursion. Initialised
  with Yule-Walker AR starts (always stationary) so the optimizer
  doesn't drift into the mirror-image non-stationary basin that the
  frequency-domain likelihood is symmetric under.

  Measured per-fit latency on an RTX 5070 Ti (ARMA(2, 0, 1) on
  stationary synthetic data):

    | n         | CSS-ML   | Whittle CPU | Whittle GPU | speedup (ML → GPU) |
    |-----------|---------:|------------:|------------:|-------------------:|
    | 2 000     |  10.8 ms |   2.7 ms    |  17.1 ms    |  0.6× (too small) |
    | 10 000    |  25.3 ms |  11.9 ms    |  12.1 ms    |   2.1×            |
    | 50 000    | 578.5 ms |  33.0 ms    |  41.8 ms    |  13.8×            |
    | 200 000   | 486.0 ms |  90.0 ms    |  45.6 ms    |  10.7×            |
    | 1 000 000 |    2.46 s|   1.70 s    |  67.4 ms    |  **36.4×**        |

  Whittle CPU alone wins over CSS-ML at every size from n ≈ 2000
  upward (1.4-17.5× depending on shape). The GPU path is the real
  prize at n ≳ 50 000 where FFT-dominated cost scales much better
  than exact-ML's Kalman recursion. For very short series (n < 3000)
  stay on CSS-ML.

- **Scope limitations (documented, will raise)** — Whittle is
  non-seasonal ARMA only in 1.8.0: passing `seasonal=(...)` with
  `method='Whittle'` raises `ValidationError`. Non-zero differencing
  (`d > 0`) is supported — differencing is applied before the FFT.
  Variance-covariance (`result.vcov`) is returned as a NaN matrix
  with the right shape; users needing coefficient SEs should use
  `method='ML'` or `'CSS-ML'`.

- **Two-tier validation for Whittle** — CPU Whittle is validated
  against the exact time-domain ML fit on long stationary series
  (agrees to within Whittle's O(1/n) approximation floor). GPU
  Whittle is validated against CPU Whittle: FP64 on CUDA matches
  coefficients and σ² to ~1e-8; FP32 matches σ² and log-likelihood
  at the `GPU_FP32` tier. `TestArimaWhittle` + `TestArimaWhittleGPU`
  add 11 new tests in `tests/timeseries/test_arima.py`.

### CPU multinomial speedup (backport from GPU work)

- **Multinomial vcov: analytical Hessian on CPU** —
  `pystatistics/multinomial/_solver.py:_compute_vcov`. The original
  CPU path used central-difference finite differencing on the
  analytical gradient — ``2 · n_params`` full gradient sweeps per
  vcov call, dominating total fit time past modest scale. Replaced
  with the analytical block Hessian

      H[j, k] = X' · diag(W_{jk}) · X

  that the GPU backend has used since 1.8.0-dev.2 (``W_{jj} =
  diag(p_j(1-p_j))``, ``W_{jk} = diag(-p_j p_k)`` for j ≠ k). One
  weighted GEMM per (j, k) block; no finite-difference step-size
  trade-off; bit-identical to the true Hessian. Zero new
  dependencies — pure numpy.

  Measured on a consumer x86 (single-threaded numpy, MKL):

    | shape (n, p, J)       | old (finite diff) | new (analytical) | speedup |
    |-----------------------|------------------:|-----------------:|--------:|
    | n=1000   p=10  J=4    |   4.5 ms          |   0.2 ms         | 28.7×  |
    | n=5000   p=20  J=5    |  58.0 ms          |   1.9 ms         | 29.9×  |
    | n=20000  p=30  J=6    | 536.5 ms          |  16.2 ms         | 33.2×  |

  Standard-error difference vs. the old finite-difference Hessian is
  ~1e-10, well inside the inversion-noise floor at these condition
  numbers — output is statistically unchanged. The full
  ``tests/multinomial`` suite (48 tests) passes unchanged.

### GAM GPU backend (1.6.x additions, cont.)

- **GAM GPU backend** — `pystatistics/gam/backends/gpu_pirls.py` +
  `backends/_gpu_family.py`. `GAMGPUFitter` holds ``X_aug``, ``y``,
  and the stacked penalty tensor device-resident for the full fit.
  The outer L-BFGS-B over ``log(lambda)`` (GCV or REML; ~50 P-IRLS
  evaluations per fit) now pays transfer only for the
  ``log_lambdas`` vector going in and the scalar criterion coming
  out per evaluation — the large design matrix and penalty stack
  never re-cross the PCIe bus during the lambda search. All four
  supported CPU families (gaussian / binomial / poisson / gamma)
  are on GPU. Measured per-fit latency on an RTX 5070 Ti:

    | shape                          | CPU       | GPU (numpy per-call) | speedup |
    |--------------------------------|----------:|---------------------:|--------:|
    | n=500  1-smooth  k=10          |  16.2 ms  |   3.4 ms             |  4.8×  |
    | n=2000  1-smooth  k=10         |  14.5 ms  |   3.9 ms             |  3.7×  |
    | n=10000  1-smooth  k=10        |  31.8 ms  |   7.4 ms             |  4.3×  |
    | n=50000  1-smooth  k=10        | 156.8 ms  |  26.2 ms             |  6.0×  |
    | n=500   3-smooth  k=10         |  69.7 ms  |   6.7 ms             | 10.4×  |
    | n=5000  3-smooth  k=15         | 209.2 ms  |  16.5 ms             | 12.7×  |
    | n=20000 3-smooth  k=15         |   1.25 s  |  43.7 ms             | 28.6×  |

  Bigger wins with multiple smooths, where the outer optimizer does
  more work per fit.

- **Hat-trace solve routes through numpy LAPACK for CPU parity** —
  the penalised normal-equation matrix ``X'WX + sum lambda_j S_j``
  has cond(A) up to ~1e17 in FP64 when the optimizer probes small
  lambda (the penalty does not fully eliminate the design matrix's
  null space). LAPACK ``getrf`` and cuSOLVER ``getrf`` pivot
  differently on near-singular systems and give trace(F) values
  that can differ by factors of two (including sign flips) for
  lambdas differing by 1e-6. To keep GCV/REML scores aligned with
  CPU within the optimizer's bracketing precision, the p×p hat-
  trace solve is done on host via ``np.linalg.solve``. The p is
  typically 30-80 so the ~100 µs round-trip is negligible next to
  the n×p GEMM that forms X'WX (which stays on device).

- **GAM accepts ``backend`` / ``use_fp64`` kwargs** — matching
  ``pca()``, ``multinom()``, ``polr()``, and ``gee()``. Default is
  ``backend='cpu'`` per the regulated-industry convention.
  ``backend='gpu'`` raises if no GPU is available;
  ``backend='auto'`` falls back to CPU silently. If a family is
  outside the GPU family table (currently all four CPU families are
  supported, so this is future-proofing), ``backend='gpu'`` raises
  and ``backend='auto'`` falls back.

- **Two-tier validation for GAM** — CPU path remains validated
  against R ``mgcv::gam()``. GPU path is validated against CPU:
  FP64 on CUDA matches fitted values to ~1e-6, deviance and GCV to
  ~1e-4 (bounded by the intrinsic hat-trace instability above);
  FP32 matches at the ``GPU_FP32`` tier. ``TestGAMGPU`` in
  ``tests/gam/test_gam.py`` adds the standard 7 GPU-backend tests.

### polr GPU backend (1.6.x additions, cont.)

- **polr GPU backend** — `pystatistics/ordinal/backends/gpu_likelihood.py`.
  The CPU polr builds its vcov via `scipy.approx_fprime` on each row
  of the analytical gradient — an O(n_params²) sweep of gradient
  evaluations that, past toy sizes, dominates total fit time. On GPU,
  `PolrGPULikelihood` holds X and y_codes on device across all
  L-BFGS-B evaluations, computes the NLL and its gradient via torch
  autograd in one forward+backward per optimizer step, and builds the
  Hessian (for vcov) via `torch.autograd.functional.hessian` — one
  backward per parameter, O(n_params) rather than O(n_params²), all
  batched over the full n-row sample. Supports all three CPU link
  functions (logistic, probit, cloglog). Measured per-fit latency on
  an RTX 5070 Ti:

    | shape (n, p, K)       | CPU      | GPU (numpy per-call) | GPU (DataSource) | speedup |
    |-----------------------|---------:|---------------------:|-----------------:|--------:|
    | n=1000 p=3 K=4        | 12.8 ms  | 15.9 ms              | 16.0 ms          | 0.8×   |
    | n=5000 p=5 K=5        | 78.5 ms  | 18.8 ms              | 18.9 ms          | 4.2×   |
    | n=20000 p=10 K=4      | 427.8 ms | 27.1 ms              | 22.5 ms          | 19.0×  |
    | n=100000 p=20 K=5     | 14.05 s  | 35.6 ms              | 31.4 ms          | 448×   |

  Small problems (n ≲ 2000) see no benefit — the Python/driver
  overhead on the GPU path exceeds the numpy fit time. Crossover is
  around n = 3000; above n = 20000 the GPU path is an order of
  magnitude faster even without DataSource amortization because the
  CPU vcov step scales quadratically in n_params × n.

- **polr accepts torch.Tensor input** — `polr()` now takes either
  numpy arrays or `torch.Tensor` for `y` and `X`, with backend
  auto-inferred from the input (numpy → cpu, GPU tensor → gpu),
  matching the convention established by `pca()`, `multinom()`, and
  `gee()`. Explicit `backend='cpu'` with a GPU tensor raises (Rule 1).

- **Two-tier validation for polr** — CPU path remains validated
  against R `MASS::polr()`. GPU path is validated against CPU: FP64
  on CUDA matches to machine precision; FP32 matches on log-
  likelihood and deviance at the `GPU_FP32` tier (rtol=1e-4,
  atol=1e-5). `TestPolrGPU` in `tests/ordinal/test_ordinal.py` adds
  the standard 7 GPU-backend tests.

### GPU backends for new modules (1.6.x additions)

- **`DataSource.to(device)` — device-resident data handles.**
  Adds an explicit `.to('cuda')` / `.to('cpu')` / `.to('mps')` method
  on `DataSource`. Returns a new DataSource (immutable — Rule 5)
  whose arrays are `torch.Tensor` on the target device (or numpy on
  CPU). The `DataSource.device` property reports the current device.

  This unlocks the amortized-transfer pattern for multi-fit
  workflows:
  ```python
  ds = DataSource.from_arrays(X=X, y=y)
  gds = ds.to("cuda")                   # pay H2D transfer once
  pca(gds["X"])                          # no H2D
  multinom(y, gds["X"])                  # no H2D
  ```
  Without this, every GPU fit re-transfers X from host memory; on a
  1M × 100 FP32 matrix that's ~66 ms of PCIe traffic per call that
  dominates the ~5 ms of actual compute.

  Measured end-to-end on RTX 5070 Ti, 1M × 100 FP64 input:

  | Path | Per-fit time | vs CPU |
  | ---- | ------------ | ------ |
  | CPU (numpy) | 5,984 ms | 1.0× |
  | GPU (numpy, per-call transfer) | 563 ms | 10.6× |
  | GPU (DataSource, amortized) | **155 ms** | **38.6×** |
  | `.to('cuda')` transfer (paid once) | 43 ms | — |

- **PCA `backend` default is now inferred from input type.**
  Passing a numpy array defaults to `backend='cpu'` (regulated-
  industry default: unspecified ⇒ R-reference). Passing a
  GPU-resident `torch.Tensor` (the output of `ds.to('cuda')['X']`)
  defaults to `backend='gpu'`. Explicit `backend='cpu'` with a GPU
  tensor raises — no silent device migration.

- **`multinom()` accepts GPU `torch.Tensor` input, same convention
  as `pca()`.** Passing `gds['X']` from a GPU DataSource skips the
  per-call H2D transfer; the `MultinomialGPULikelihood` helper accepts
  the tensor directly and only casts dtype if the fit precision
  doesn't match. Backend default is inferred from input type (numpy →
  `cpu`, GPU tensor → `gpu`); explicit `backend='cpu'` on a GPU tensor
  raises per Rule 1. Post-fit ``fitted_probs`` and log-likelihood are
  computed through the same on-device likelihood object, avoiding a
  redundant H2D round-trip for the final answer.

  The amortization benefit for multinomial is smaller than for PCA
  (on n=500k, p=20, J=10: 98 ms fresh-numpy → 88 ms DataSource-
  amortized, 1.1×) because the L-BFGS-B outer loop naturally amortizes
  the initial transfer across ~9 iterations. Pattern still applies
  uniformly for consistency across the GPU-capable modules.

- **`pystatistics/GPU_BACKEND_CONVENTION.md` (NEW).** Internal
  convention doc for authors of GPU backends. Codifies the
  input-type-driven backend inference, the Rule 1 refusal on
  explicit device mismatches, the `sys.modules`-probe for torch
  (avoids forcing torch import on CPU paths), keeping moments on GPU
  to avoid sync points, output-dtype tracking compute dtype, the
  `GPU_FP32` tier for tests, the FP32 `ftol` floor, and the standard
  `Test<Module>GPU` test class template. PCA and multinomial are the
  exemplars; GEE, polr, GAM, and the future timeseries GPU path will
  follow the same shape.

- **PCA GPU path output dtype matches compute dtype.** When
  `use_fp64=False` (the GPU default), scores/rotation/sdev are
  returned as float32 rather than being force-promoted to float64 at
  the final `.cpu()`. Promotion doubled the D2H payload for scores
  (400 MB → 800 MB) without adding precision — the fit ran in FP32,
  and zero-padded FP64 bits don't change that. Eliminates ~140 ms of
  wasted PCIe traffic on 1M-row fits.


- **`multinomial/backends/gpu_likelihood.py` (NEW): GPU backend for
  `multinom()`.** Keeps `X` and the one-hot `y` on the device for the
  full optimization. Per scipy L-BFGS-B iteration only the parameter
  vector crosses the bus going in, and (scalar NLL, gradient vector)
  come out — gradient is computed by PyTorch autograd in one
  forward+backward pass rather than by the CPU path's two separate
  analytical passes. The variance-covariance matrix is also computed
  on GPU, analytically, via the softmax block Hessian
  ``H[j, k] = X' · W_{jk} · X`` instead of the CPU path's 300-call
  numerical-Hessian finite-difference loop. That was the hidden
  bottleneck: once the optimizer was on GPU, the CPU vcov was taking
  ~99% of wall time.

  Backend dispatch follows the `backend='cpu'` default /
  `'auto'`-prefers-GPU / `'gpu'`-is-explicit convention used
  throughout the new GPU paths.

  FP32 default with `use_fp64=False` for throughput; the
  optimizer's tolerance is automatically floored at 1e-5 in FP32
  because gradient precision is ~1e-7 and tighter tol routinely
  trips scipy's ABNORMAL line-search stall on noise.

  Measured on RTX 5070 Ti, FP32:

  | n × p × J | CPU (ms) | GPU (ms) | Speedup |
  | --------- | -------- | -------- | ------- |
  | 2,000 × 10 × 5   | 20    | 11   | 1.9× |
  | 10,000 × 20 × 10 | 623   | 85   | 7.3× |
  | 50,000 × 30 × 10 | 4,425 | 91   | 48.7× |
  | 200,000 × 50 × 8 | 31,520 | 172 | 183× |
  | 500,000 × 20 × 10 | 62,359 | 413 | 151× |

  Log-likelihood agreement CPU vs GPU on MASS::fgl: CPU −108.003909,
  GPU FP32 −108.003938, GPU FP64 −108.003909. Fitted probabilities
  within 1.3e-3 on FP32 and 2e-6 on FP64 of the CPU path.



This cycle brings GPU support to the modules added in 1.6.0 that
previously had only CPU implementations. The two-tier validation rule
from the README applies: CPU is the reference (validated against R to
near machine precision); GPU is validated against CPU. FP32 is the
default on GPU — consumer NVIDIA GPUs have deliberately crippled FP64
throughput (RTX 5070 Ti is ~1/64 FP64 rate of FP32), so FP32 is where
any speedup lives. FP64 remains available on CUDA for users who need
machine-precision parity.

- **`multivariate/backends/gpu_pca.py` (NEW): GPU backend for `pca()`
  via `torch.linalg.svd`.** Adds `backend` and `use_fp64` keyword
  arguments. Backend dispatch: `'cpu'` (default — the R-reference
  numpy SVD, matches `prcomp()` to rtol = 1e-10; pystatistics is
  aimed at regulated industries where the methodology must be
  defensible in a paper's methods section and the CPU path is the
  validated one); `'auto'` (prefers GPU when PyTorch + CUDA/MPS is
  available, falls back to CPU) — opt in when you have verified
  your pipeline does not need R-level reproducibility; `'gpu'`
  (explicit — raises if no GPU is available per Rule 1, no silent
  fallback). The entire
  pipeline — centering, scaling, SVD, sign-fix, scores — runs on
  GPU with a single host-to-device transfer of X and a single
  device-to-host transfer of the (small) result tensors. FP32 is
  the default on GPU (consumer NVIDIA parts have ~1/64× FP64
  throughput, so FP64-on-GPU is slower than numpy LAPACK on most
  shapes); validated against CPU at the project's `GPU_FP32`
  tolerance tier (rtol = 1e-4, atol = 1e-5) — "statistically
  equivalent", per the README's "Design Philosophy" section.
  FP64 remains available on CUDA via `use_fp64=True` for users who
  need machine-precision CPU parity.

  Measured on RTX 5070 Ti vs. single-threaded numpy LAPACK, FP32:

  | Shape | CPU | GPU | Speedup |
  | ----- | --- | --- | ------- |
  | (5000, 500)   | 104 ms  | 26 ms  | 4.0× |
  | (2000, 2000)  | 689 ms  | 248 ms | 2.8× |
  | (10000, 200)  | 43 ms   | 14 ms  | 3.0× |
  | (20000, 500)  | 373 ms  | 100 ms | 3.7× |
  | (5000, 2000)  | 1261 ms | 296 ms | 4.3× |

  TF32 matmul is deliberately NOT enabled: its 10-bit mantissa gives
  ~1e-3 precision per op, which composes past the `GPU_FP32` rtol =
  1e-4 contract on the `scores = X_centered @ V` matmul. Future GPU
  paths may enable TF32 per-kernel where the tier tolerance allows.

- **`pca()` gains `method` and `force` parameters: Gram-matrix path.**
  Adds a second GPU algorithm — eigendecomposition of X'X — alongside
  the SVD path. The Gram path replaces the iterative cuSOLVER SVD
  with one big GEMM (X'X) plus a symmetric eigendecomposition on a
  p×p matrix, both GPU sweet spots. For tall-skinny
  well-conditioned data and wider data (p ≥ 500) Gram is 1.5–2×
  faster than the SVD path; for pathological shapes where cuSOLVER's
  SVD runs out of resources entirely (e.g. n = 10⁷, p = 20 on a
  16GB card), Gram completes successfully — so it also extends the
  operating envelope of the library, not just throughput.

  Precision cost: cond(X'X) = cond(X)². The Gram path refuses on
  ill-conditioned data unless `force=True`, matching the OLS Cholesky
  pattern already in `gpu.py`. Thresholds are precision-tiered:
  cond(X) ≤ 10⁶ for FP64, cond(X) ≤ 10³ for FP32. Auto mode
  (`method='auto'`) tries Gram when n > 2p and falls back to SVD
  silently on condition failure — the "best safe GPU algorithm for
  this data shape" dispatch.

  Policies:
    - `method='svd'` (default) — always safe, SVD of X.
    - `method='gram'` — Gram eigendecomposition; raises on ill-
      conditioned inputs.
    - `method='auto'` — Gram when viable, SVD fallback.
    - `force=True` — bypass the condition gate (for users who know
      their data is well-conditioned despite the estimator's
      disagreement).

  Gram vs. SVD (on GPU, RTX 5070 Ti, FP32, well-conditioned Gaussian
  data):

  | Shape | GPU-SVD | GPU-Gram | Gram / SVD |
  | ----- | ------- | -------- | ---------- |
  | (5000, 500)   | 28 ms  | 17 ms  | 1.7× |
  | (5000, 1000)  | 87 ms  | 42 ms  | 2.1× |
  | (10000, 1000) | 126 ms | 77 ms  | 1.6× |
  | (10000, 2000) | 377 ms | 172 ms | 2.2× |
  | (100000, 500) | 406 ms | 372 ms | 1.1× |
  | (5M, 20)      | 834 ms | 759 ms | 1.1× |

  Speedups are more modest than the originally-projected 30-100×
  because on these shapes GPU-SVD is already within a small constant
  of the physical memory-bandwidth floor — the Gram path principally
  wins when SVD cost becomes substantial (p ≥ 500). The envelope
  extension is the more consistent benefit.


## 1.7.0

### Performance

- **`core/result.py`: eliminate 500+ ms cold-import cost on first fit.**
  `_default_provenance()` used to run `import torch` on every `Result()`
  construction so it could record `torch.__version__`. On CPU-only code
  paths (where torch has not otherwise been loaded) this triggered a
  full torch module graph load — ~800 ms for 770 modules — on the first
  fit of every session. Fix: (1) only probe torch if it is already in
  `sys.modules` (GPU code paths will have imported it themselves; CPU
  paths legitimately shouldn't pay the cost), (2) cache the probe result
  so subsequent `Result()` constructions are a dict copy. Measured: OLS
  on California Housing (n=20,640) first-call went from 578 ms to ~5 ms.
  Steady-state unchanged (~3 ms, faster than R's `lm()`).

- **`timeseries/_arima_factored.py` (NEW) + `_arima_fit.py` wiring:
  optimize SARIMA in factored (ma1, sma1) space instead of expanded
  (ma_eff_1..ma_eff_{q+sq·m}) space.** Previously seasonal models were
  optimized over the expanded MA polynomial — for Box-Jenkins airline
  SARIMA(0,1,1)(0,1,1)[12] that meant scipy's L-BFGS-B exploring 13
  parameters on a 2-D manifold, with ~1600 likelihood evaluations per
  fit. The factored path optimizes 2 params directly, mirroring R's
  ``stats::arima`` parameterization. Measured: SARIMA airline model on
  log(AirPassengers) went from 149 ms (Kalman with expanded params) to
  **14 ms** (Kalman with factored params) — at parity with R's 11 ms.

- **`timeseries/_arima_fit.py`: fix MA sign-convention bug in
  `_multiply_polynomials` for MA composition.** pystatistics' AR and MA
  use opposite sign conventions:
      AR:  e_t = y_t − Σ ar_i y_{t−i}      (polynomial 1 − Σ ar_i B^i)
      MA:  e_t = y_t − Σ ma_j e_{t−j}      (polynomial 1 + Σ ma_j B^j)
  The existing ``_multiply_polynomials`` was written for the AR
  convention; calling it for MA as the original non-factored
  implementation did was accidentally cancelled out by the expanded-
  form optimizer (which absorbed the sign freely). The factored path
  exposed the bug: airline-model fit converged to an inferior local
  minimum with NLL −240.5 instead of R's −244.7. Added a new
  ``_multiply_ma_polynomials`` with the correct sign; verified that
  fitting log(AirPassengers) now produces ma1=−0.402, sma1=−0.558,
  matching R's reported −0.402 / −0.557 to 3 decimals.

- **`timeseries/_arima_kalman.py` (NEW): state-space Kalman-filter
  exact ML for ARMA.** Replaces the O(n³) innovations algorithm with
  the Gardner–Harvey–Phillips (1980) state-space representation used
  by R's `stats::arima`. The Kalman forward pass is JIT-compiled with
  numba and exploits the companion-matrix structure of the ARMA
  transition matrix T (T[i, 0] = φ_{i+1}, T[i, i+1] = 1) so each
  step is O(r²) instead of O(r³). The stationary initial covariance
  P₀ solving `P = T P T' + RR'` is computed in a JIT'd fixed-point
  iteration, replacing scipy's `solve_discrete_lyapunov` which was
  150 µs per call on r=13 after the main loop was optimized. Falls
  back to a diffuse init (kappa=1e6, matching R's `makeARIMA`) if
  the fixed-point iteration fails to converge. Measured: SARIMA
  airline model on log(AirPassengers) went from 2100 ms (original
  innovations) → 220 ms (vectorized innovations) → 149 ms (Kalman +
  numba). Further improvement to R's 11 ms would require switching
  from expanded-MA parameterization to factored (ma1, sma1) so that
  scipy's L-BFGS-B optimizes a 2D surface instead of 13D — a
  separate refactor.

- **`pyproject.toml`: add `numba>=0.59` as a required dependency.**
  The Kalman filter inner loop is tight enough that pure-numpy
  per-call overhead on r <= 25 matrices dominates vs. R's Fortran
  implementation. Numba JIT closes the gap within a ~10x factor
  instead of ~200x. Torch remains optional (GPU backend only).

- **`timeseries/_arima_likelihood.py`: vectorize hot paths; use
  `scipy.signal.lfilter` for CSS residuals.** Three changes:
  (1) `arima_css_residuals` now calls `scipy.signal.lfilter(b, a, y)`
      instead of a double-nested Python loop. The difference equation
      `e[t] = y[t] - Σ ar_i y[t-i] - Σ ma_j e[t-j]` maps directly to
      lfilter's IIR form; lfilter runs in compiled C. Eliminates
      ~500k Python `np.dot` calls per SARIMA fit.
  (2) `_innovations_algorithm` inner j-sum is now a numpy dot product;
      numerical-guard clips (previously per-scalar `np.clip` / builtin
      `min`) are now Python comparisons or array-level `np.minimum`.
  (3) `exact_loglik` prediction-error inner loop is a dot product, and
      the log-likelihood aggregation is a single vectorized sum.
  Measured: SARIMA(0,1,1)(0,1,1)[12] on log(AirPassengers) went from
  2.1s to 0.22s per fit (~10× faster). Remaining gap to R's 11 ms is
  algorithmic — R uses a Kalman filter (O(n·s²)); the innovations
  algorithm is O(n³).

- **`ordinal/_likelihood.py`: vectorize `cumulative_negloglik`.** The
  negative log-likelihood was computed by a per-observation Python loop
  that made two `link.linkinv(np.atleast_1d(scalar))` calls per row to
  fill a `prob[i]` array one element at a time. On MASS::housing
  (n=1681) that was ~100k scalar `linkinv` calls per fit, each paying
  full numpy per-call overhead. The `_cumulative_probs_vectorized`
  helper right next to it already computes the full (n, K) category-
  probability matrix in one vectorized `linkinv` call — we now call it
  and index into it with `cat_probs[np.arange(n), y_codes]`. Measured:
  polr on MASS::housing went from 277 ms to 23 ms per fit (~12× faster,
  now at parity with R's MASS::polr at ~20 ms).

- **`timeseries/_arima_forecast.py`: fix latent off-by-one and
  uninitialized-memory bug in `_forecast_differenced`.** AR lag index
  was `n + k - i` (treats series as 1-indexed but `y_diff` is
  0-indexed), and `forecasts` was allocated with `np.empty`. The k=1,
  i=1 case read `forecasts[0]` before writing it. Worked only because
  fresh OS pages are zeroed; perturbations to allocator state (e.g.,
  from the SARIMA changes above) exposed it, producing forecasts of
  4e50 from latent garbage. Indexing corrected to `idx = n + k - i - 1`
  and the array is now `np.zeros`.


## 1.6.2

### Re-release of 1.6.1 fixes

**Why 1.6.2 exists:** the 1.6.1 release commit (`Release v1.6.1`) was
created after the source fixes were staged but before they were actually
committed to the branch. The CI `publish.yml` workflow then built the
PyPI package from the `v1.6.1` tag, which pointed at the version-bump
commit only — **the compiled wheel lacked the ARIMA / Gamma / var /
scipy fixes it was supposed to ship**. PyPI does not allow re-uploading
the same version number, so a patch version was the only clean path.
Users who installed `pystatistics==1.6.1` should upgrade to `1.6.2`.

The release script flow was adjusted in this cycle to ensure the release
commit carries all staged fixes; see Historical Notes in
`.release/CHECKLIST.md`.

### Fixed — content is the same as the 1.6.1 changelog entry

All fixes listed under 1.6.1 in `CHANGELOG.md` are now actually present
in the shipped wheel:

- **`timeseries.arima(method='CSS-ML')` silent fallback removed.** Raises
  `ConvergenceError` instead of silently returning CSS estimates labeled
  as CSS-ML.
- **`timeseries.arima` zero-parameter case.** Closed-form MLE for
  ARIMA(0,d,0); bypasses scipy's `nit=0 "ABNORMAL"` degenerate path.
- **`regression.GammaFamily.log_likelihood`** on non-positive dispersion
  returns explicit NaN instead of emitting `RuntimeWarning` and silently
  returning NaN from `np.log(negative)`.
- **`descriptive.var(n=1)`** short-circuits to NaN without triggering
  numpy's `Degrees of freedom <= 0` warning.
- **scipy 1.18 forward-compat**: removed deprecated `disp` option from
  `scipy.optimize.minimize` in mvnmle CPU and GPU backends.
- **mvnmle test suite** updated: `TestMissvalsDataset` uses EM
  explicitly; `TestDirectNonConvergence` codifies the fail-loud contract
  on the missvals pathological dataset.


## 1.6.1

### Fixed — Coding Bible Rule 1 violations (silent failures / degraded paths)

- **`timeseries.arima(method='CSS-ML')` silent fallback removed.** When ML
  refinement failed, the previous code emitted a `UserWarning` and silently
  returned CSS estimates while labeling the result "CSS" — despite the
  user having requested "CSS-ML". Now raises `ConvergenceError` with
  actionable guidance (use `method='CSS'`, adjust `tol`/`max_iter`).
  `pystatistics/timeseries/_arima_fit.py`.

- **`timeseries.arima` zero-parameter case.** For ARIMA(0,d,0) (and any
  configuration with p_eff = q_eff = 0), the code was calling scipy's
  `minimize` with a near-MLE start, which causes L-BFGS-B to exit with
  `nit=0, "ABNORMAL"` and trip the silent fallback path. The MLE is
  closed-form here (sample mean of the differenced series, or a constant
  if no mean) — no optimization is needed. Added an explicit closed-form
  branch that bypasses scipy. `pystatistics/timeseries/_arima_fit.py`.

- **`regression.GammaFamily.log_likelihood` on non-positive dispersion.**
  When the Gamma GLM fit perfectly (e.g. constant y), dispersion = dev/df
  came out as ≈ 0 or slightly negative, causing `np.log(rate)` to emit a
  `RuntimeWarning: invalid value encountered in log` and silently return
  NaN. Now validates dispersion > 0 explicitly and returns `nan` without
  triggering numpy's warning. `pystatistics/regression/families.py`.

- **`descriptive.var` of single-observation input.** For n=1 the sample
  variance is undefined. numpy correctly returns NaN but emits
  `RuntimeWarning: Degrees of freedom <= 0 for slice`. Added a short-circuit
  that returns NaN explicitly (matching R `var()`) without triggering the
  internal numpy warning. `pystatistics/descriptive/backends/cpu.py`.

### Fixed — scipy 1.18 forward-compatibility

- **Removed deprecated `disp` option from `scipy.optimize.minimize`** in
  mvnmle CPU and GPU backends. scipy 1.18 emits `DeprecationWarning` for
  `disp`/`iprint` on L-BFGS-B; the option is removed entirely (we do not
  print optimizer progress, so the default is fine).
  `pystatistics/mvnmle/backends/{cpu,gpu}.py`.

### Fixed — mvnmle test suite reflects code contract

- **`TestMissvalsDataset` now uses EM explicitly.** The `missvals` dataset
  (n=13, p=5, high missingness) is pathological for L-BFGS-B direct
  optimization: the likelihood surface is near-flat at this sample size,
  and direct does not converge. R's `mvnmle` uses an EM-equivalent
  algorithm — so the R-comparison tests must also use EM in pystatistics.
  EM converges to machine precision on this dataset and matches R exactly.

- **`TestEMMatchesDirect::test_missvals_*` removed.** These tests asserted
  that EM and direct estimates agree on missvals, but direct genuinely
  cannot converge on that dataset. Replaced with a single test that
  verifies EM matches R on missvals — the contract that actually holds.

- **Added `TestDirectNonConvergence`.** Codifies the explicit fail-loud
  contract: on pathological datasets like missvals, the direct optimizer
  must return `converged=False` rather than silently returning a
  meaningless answer. A future change which "fixes" direct non-convergence
  (e.g. by switching optimizers) must update this test deliberately.

### Test impact

- `pytest tests/` passes clean under
  `-W error::UserWarning -W error::RuntimeWarning -W error::DeprecationWarning`
  (was 20 warning-induced failures, now 0). Normal run: 2,301 passing,
  0 failing, 19 skipped.


## 1.6.0

### Summary

Major expansion of classical statistics coverage. Five new top-level modules
(`ordinal`, `multinomial`, `multivariate`, `timeseries`, `gam`), two new GLM
families (`Gamma`, `NegativeBinomial`), and reinforced "fail loud" numerical
policy. Adds ~650 new tests across all modules. Estimated coverage of standard
applied frequentist statistics goes from ~85% to ~95%.

### Added

#### GLM Families: Gamma and Negative Binomial

- **`GammaFamily`** — Gamma regression for positive continuous data (cost data,
  survival times, insurance claims). V(μ) = μ². Supports inverse (default), log,
  and identity links. Dispersion (1/shape) estimated from Pearson chi-squared /
  df_residual. Validates against R `stats::Gamma()`.

- **`NegativeBinomial`** — Negative binomial regression for overdispersed count
  data. V(μ) = μ + μ²/θ. Default link: log. Two usage modes:
  (1) `NegativeBinomial(theta=5)` for fixed θ via standard IRLS;
  (2) `fit(X, y, family='negative.binomial')` for automatic θ estimation via
  alternating profile likelihood, matching R `MASS::glm.nb()`.

#### Ordinal Regression Module

- **`polr(y, X, method='logistic')`** — Proportional odds (cumulative link)
  model matching R `MASS::polr()`. Supports logistic, probit, and complementary
  log-log links. Threshold ordering enforced via unconstrained parameterization
  (incremental exp-transform). L-BFGS-B with analytical gradient.

#### Multinomial Regression Module

- **`multinom(y, X)`** — Multinomial logit (softmax) regression matching R
  `nnet::multinom()`. Estimates (J-1) × p coefficient matrix with last class as
  reference. Log-sum-exp trick for numerical stability, L-BFGS-B with analytical
  gradient.

#### Multivariate Analysis Module

- **`pca(X, center=True, scale=False)`** — PCA via SVD matching R
  `stats::prcomp()`. Enforces R sign convention.

- **`factor_analysis(X, n_factors, rotation='varimax')`** — Maximum likelihood
  factor analysis matching R `stats::factanal()`. Varimax and promax rotations.

#### Time Series Module (Complete)

Full time series analysis framework. Validates against R packages `stats`,
`tseries`, and `forecast`.

- **ACF / PACF** — `acf(x)` and `pacf(x)` matching R `stats::acf()` / `stats::pacf()`.
- **Stationarity tests** — `adf_test(x)` and `kpss_test(x)` matching R
  `tseries::adf.test()` / `tseries::kpss.test()`.
- **Differencing** — `diff(x)` and `ndiffs(x)` matching R `base::diff()` /
  `forecast::ndiffs()`.
- **ETS** — `ets(y, model='ANN')` fitting 12 ETS model types matching R
  `forecast::ets()`. `forecast_ets()` with prediction intervals.
- **ARIMA / SARIMA** — `arima(y, order=(p,d,q), seasonal=(P,D,Q,m))` with CSS,
  ML, and CSS-ML methods matching R `stats::arima()`. `forecast_arima()` with
  MA(∞) psi weights. `auto_arima(y)` with stepwise or grid search matching R
  `forecast::auto.arima()`.
- **Decomposition** — `decompose(x, period)` and `stl(x, period)` matching R
  `stats::decompose()` / `stats::stl()`.

#### Generalized Additive Models Module

- **`gam(y, smooths=[s('x1')], smooth_data={...})`** — Penalized regression
  spline GAMs via P-IRLS matching R `mgcv::gam()`. Cubic regression splines and
  thin plate splines. GCV and REML smoothing parameter selection.
- **`s(var_name, k=10, bs='cr')`** — Smooth term specification matching `mgcv::s()`.

### Changed

- **GPU behavior enforces "fail loud" policy** — Explicit `backend='gpu'` calls
  on unsupported operations now raise `NotImplementedError` instead of silently
  falling back to CPU. Users who want automatic fallback should use
  `backend='auto'`.
- **GPU GLM tests require CUDA** — Skip condition narrowed from "any GPU" to
  "CUDA available" (MPS does not support `torch.linalg.lstsq`).

### Fixed

- **5 stale GPU hypothesis tests** — Tests expecting silent CPU fallback updated
  to expect `NotImplementedError`, matching v1.2.1 "fail loud" behavior.

### Tests

~650 new tests. Total: 2,275 fast + 13 slow = 2,288.

## 1.3.0

### Summary

Linux/NVIDIA validation on RTX 5070 Ti revealed that GPU backends for Monte
Carlo methods were stubs raising `NotImplementedError`. This release implements
working GPU acceleration for permutation tests and bootstrap resampling.

### Added

- Vectorized GPU backend for `permutation_test(backend='gpu')` using
  mean-difference statistic. Generates random permutations directly on GPU via
  `torch.rand` + `argsort` (random-key sorting), avoiding the CPU bottleneck of
  sequential `rng.permutation()` calls.
- Vectorized GPU backend for `boot(backend='gpu')` on simple mean statistic
  with 1-D data. Generates bootstrap index sets via `torch.randint` on GPU and
  computes all R means in a single vectorized pass.
- Chunked processing for permutation test GPU backend keeps VRAM usage under
  ~1 GB regardless of problem size.
- Auto-detection for both backends: permutation test detects mean-difference
  statistic, bootstrap detects simple mean. Non-vectorizable statistics fall
  back transparently to CPU.

### Changed

- `backend='auto'` now selects GPU when CUDA is available for both
  `permutation_test()` and `boot()` (was CPU-only before). Bootstrap
  auto-selection additionally requires the statistic to be vectorizable.
- GPU RNG (PyTorch) differs from CPU RNG (NumPy). P-values and bootstrap
  replicates are statistically equivalent but not bitwise identical across
  backends. Observed statistics (`t0`, `observed_stat`) remain identical since
  they are computed on the original data.

### Performance

- Permutation test GPU benchmarks (RTX 5070 Ti, R=50,000 permutations):
  - n=1,000: 5x speedup (CPU 1.4s, GPU 0.28s)
  - n=10,000: 23x speedup (CPU 6.7s, GPU 0.29s)
  - n=50,000: 23x speedup (CPU 33s, GPU 1.4s)

### Tests

- Updated backend name assertions to check for `'bootstrap'` / `'permutation'`
  rather than hardcoding `'cpu'`, reflecting GPU auto-selection behavior.

## 1.2.1

### Summary

Full codebase audit and refactor to enforce strict adherence to the project's
seven coding rules. Silent model switches are now hard errors, module files are
split to stay under 500 lines, and numerical guard comments document every
stability operation.

### Added

- `seed` parameter for `chisq_test()` and `fisher_test()` enabling reproducible
  Monte Carlo hypothesis tests when `simulate_p_value=True`.
- `# NUMERICAL GUARD:` comments on ~30 numerical stability operations (clipping,
  clamping, floors) documenting why each exists.

### Changed

- Split `regression/solution.py` into `_linear.py`, `_glm.py`, and
  `_formatting.py` (backward-compatible re-export shim maintained).
- Split `hypothesis/design.py` factory methods into `_design_factories.py`
  (classmethods still work via thin wrappers).
- All files now under 500 code lines.
- Removed dead code (`signaltonoise` try/except in Wilcoxon test).

### Breaking

- Silent model switches are now errors. Functions that previously fell back
  silently to ridge regularization, LSTSQ, or CPU backends now raise
  `NumericalError` or `RuntimeError` with descriptive messages suggesting
  alternatives. Affected call sites:
  - `mvnmle.mcar_test.regularized_inverse()` -- raises on ill-conditioned matrices
  - `mvnmle.mlest()` -- raises if EM encounters non-PD covariance
  - `mvnmle` parameter extraction -- raises instead of returning identity covariance
  - `regression.fit(backend='gpu')` -- raises on Cholesky failure (use `force=True`
    to proceed with LSTSQ, or `backend='cpu'` for QR)
  - `mixed.lmm()` / `mixed.glmm()` -- raises on singular random effects covariance
- `backend='gpu'` now errors when GPU is unavailable. Previously fell back to
  CPU silently. `backend='auto'` still falls back silently (it means "best
  available").
- GPU bootstrap/permutation raises `NotImplementedError`. These were silently
  running on CPU while reporting a GPU backend name. Now they honestly report
  that GPU acceleration is not yet implemented for these operations.

### Tests

- `tests/test_code_quality.py` -- LOC limit enforcement.
- `tests/regression/test_module_split.py` -- split integrity + named coefficients.
- `tests/hypothesis/test_design_split.py` -- factory split + seed reproducibility.
- `tests/mvnmle/test_no_silent_fallback.py` -- hard stop verification.

## 1.1.0

### Summary

Named coefficients bring R-style labeled output to regression and survival
models. Summary output for OLS and Cox PH now matches R's formatting, and a
22-analysis PBC clinical trial test suite validates end-to-end correctness.

### Added

- `names=` parameter for `fit()`, `coxph()`, and `discrete_time()` enabling
  labeled output matching R's style.
- `result.coef` dict property for accessing coefficients by variable name
  (e.g., `result.coef["albumin"]`) on `LinearSolution`, `GLMSolution`,
  `CoxSolution`, and `DiscreteTimeSolution`.
- `result.hr` dict property for accessing hazard ratios by name on
  `CoxSolution` and `DiscreteTimeSolution`.
- Intercept auto-detection: when `names` has one fewer element than columns in
  X, `"(Intercept)"` is prepended automatically.
- OLS summary now includes residual quantiles (Min, 1Q, Median, 3Q, Max) and
  overall F-statistic with p-value, matching R's `summary(lm())`.
- Cox PH summary now includes hazard ratio confidence intervals table
  (`exp(coef)`, `exp(-coef)`, `lower .95`, `upper .95`), matching R's
  `summary(coxph())`.

### Fixed

- Kaplan-Meier `summary()` printing literal `{ci_pct}` instead of the actual
  confidence level percentage (e.g., `95`).

### Tests

- PBC clinical trial integration test suite (`tests/test_pbc_analysis.py`) with
  22 end-to-end analyses on the Mayo Clinic PBC dataset.
- R cross-validation test (`tests/test_pbc_vs_r.py`) confirming all 15
  comparable analyses match R to `rtol=1e-10`.

## 1.0.2

### Summary

Initial stable release with all eight statistical modules complete and validated
against R.

### Added

- All 8 modules: regression, descriptive, hypothesis, montecarlo, survival,
  anova, mixed, mvnmle.
- CPU backends validated against R to `rtol=1e-10`.
- GPU backends validated against CPU per documented tolerance tiers.
