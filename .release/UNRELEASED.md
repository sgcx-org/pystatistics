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
