# Unreleased Changes

> This file tracks all changes since the last stable release.
> Updated by whoever makes a change, on whatever machine.
> Synced via git so all sessions (Mac, Linux, etc.) see the same state.
>
> When ready to release, run: `python .release/release.py --status`
> and follow the manual release flow in the script docstring.

## Changes

- **mvnmle: standard errors and confidence intervals.** `MVNSolution` now
  reports the uncertainty of its estimates. `vcov` is the asymptotic covariance
  of the means and covariance entries (labelled by `parameter_names`), the
  inverse of the exact observed information of the observed-data likelihood —
  the valid basis under missing at random, unlike the expected information. It
  is computed in float64 on the CPU from the data and the estimates, whatever
  backend fitted the model, on first use (new modules
  `mvnmle/_information.py`, `mvnmle/_inference.py`). New accessors:
  `standard_errors` and `conf_int` (means), `covariance_standard_errors` /
  `covariance_conf_int`, `sd_standard_errors` / `sd_conf_int` (log-scale
  intervals), `correlation_standard_errors` / `correlation_conf_int` (delta
  method, Fisher-z intervals); `mlest(..., conf_level=0.95)` sets the level.
  Inference on a fit that did not converge raises `ConvergenceError`. Checked
  against finite-difference Hessians; 95% intervals cover 94–95% in a
  simulated MAR study with columns on scales from 0.1 to 10.
- **mvnmle: the default fit converges on data whose columns differ in scale
  (estimates change within optimizer tolerance).** The direct and EM methods
  now fit the model to columns standardized by their observed mean and
  standard deviation and map the estimates and log-likelihood back exactly
  (`mvnmle/_standardize.py`; `info['standardized']` records it). On the NHANES
  2017–2018 cardiometabolic panel (11 variables, triglycerides in mg/dL next to
  HbA1c in %) the default CPU fit went from not converging in 100 iterations to
  converging in 26, at a slightly higher log-likelihood than a 241-iteration
  raw-scale fit. The EM convergence tolerance becomes scale-free, as in R's
  `norm`. The default `max_iter` of the direct method rises from 100 to 500:
  R's `nlm` default of 100 is exhausted by small, heavily incomplete problems
  such as the bundled `missvals` data (now 104 iterations).
- **mvnmle: non-convergence is a Python warning.** `mlest` emits the new
  `pystatistics.core.ConvergenceWarning` (a `UserWarning`) when it returns a
  fit with `converged=False`, so it is visible without inspecting the result;
  `warnings.simplefilter('error', ConvergenceWarning)` turns it into an error.
- **mvnmle: variable names.** A DataFrame's column labels, or
  `mlest(X, names=[...])` for an array, now travel with the fit:
  `MVNDesign.names`, `MVNSolution.names`, `parameter_names`, `to_dict()['names']`,
  and the report. `analyze_patterns(data, names=...)` gives each pattern
  `variable_names`, `observed_variables` and `missing_variables`. Unnamed
  columns are `x0, x1, ...`. Names that disagree with a DataFrame's columns,
  duplicates, or the wrong count raise `ValidationError`.
- **mvnmle: a compact, labelled `summary()` (output changes).** The report now
  lists each variable by name with its mean and standard deviation, standard
  errors and intervals, and the correlations as named pairs with standard
  errors and intervals — the 10 largest in absolute value by default
  (`summary(n_correlations=None)` lists all) — instead of `mu[0]`/`sd[0]` rows
  and an unlabelled p x p matrix. Values are rounded to the precision their
  standard error supports. A non-converged fit's report omits the inference
  columns and says why.
- **mvnmle: `summary()` returns a `Summary` object, not a string (breaking).**
  Printing it, or its `repr`, shows the report as before; `str(fit.summary())`
  gives the text. The numbers behind the report are available without parsing
  it: `summary["means"]`, `summary["sds"]` and `summary["correlations"]` are
  `SummaryTable`s (row and column labels, a read-only `values` array,
  `column()`, `to_dict()`, `to_dataframe()`), the correlation table holds every
  pair whatever `n_correlations` prints, and `summary.fit` holds the fit
  statistics. The new `pystatistics.core.Summary` / `SummaryTable` classes
  (`core/summary.py`) are the library-wide shape other modules will move to;
  the shared Jupyter repr accepts either return type.
- **mvnmle: standard errors checked against R.** New fixture
  `tests/mvnmle/references/se_lavaan_reference.json` (generator
  `generate_se_fixtures.R`): lavaan 0.7.4 saturated model, `missing='ml'`,
  analytic observed information. Estimates and standard errors of means,
  covariances and correlations agree within 2e-5 on `apple`, `missvals` and a
  simulated MAR set with column scales from 0.1 to 1000.
- **Every `summary()` returns a `Summary` object, not a string (breaking).**
  The change made to mvnmle above now covers the whole library: linear and
  generalized linear models, deviance tables, ANOVA and post-hoc tests,
  hypothesis tests, descriptive statistics, bootstrap and permutation tests,
  mixed models, GAMs, multinomial and ordinal regression, PCA and factor
  analysis, survival models, MICE and pooling, the MCAR test, and the time-series
  fits and forecasts. Printing a summary, or its `repr`, shows the same report as
  before, character for character; code that used the return value as a string
  (`in`, `split`, concatenation, `==`) must use `str(fit.summary())`. The numbers
  behind each report are now available without parsing it, e.g.
  `fit(X, y).summary()["coefficients"]` (columns `estimate`, `SE`, `t_value`,
  `p_value`), `summary["forecast"]` for ARIMA/ETS forecasts, and `summary.fit`
  for scalars such as `r_squared`, `aic` or `p_value`; each module's
  `_summary.py` docstring lists its tables. Some tables hold more than the report
  prints (every Kaplan-Meier time point, unblanked factor loadings, multinomial
  p-values).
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
