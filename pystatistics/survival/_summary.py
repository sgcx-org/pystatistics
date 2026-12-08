"""
Summaries of survival fits and tests.

``summary()`` of every survival solution returns a
:class:`~pystatistics.core.summary.Summary`; each printed report is rendered
from the tables and fit statistics below, so the text and the numbers cannot
drift apart.

Tables (``summary[name]``):

* ``"survival"`` (KMSolution) -- one row per event time (``"1"``, ``"2"``, ...);
  columns ``time``, ``n_risk``, ``n_events``, ``survival``, ``SE``, ``lower``,
  ``upper``. The report prints the first 20 rows; the table holds all of them.
* ``"strata"`` (StratifiedKMSolution) -- one row per stratum label; columns
  ``n_observations``, ``n_events_total``, ``median_survival`` (NaN when the
  curve never reaches 0.5). Each stratum's curve is also available as
  ``"survival_<label>"`` (the ``"survival"`` table of that stratum's summary).
* ``"coefficients"`` (CoxSolution, DiscreteTimeSolution) -- one row per
  covariate; columns ``estimate``, ``SE``, ``z_value``, ``p_value``,
  ``hazard_ratio``. A robust Cox fit adds ``naive_SE`` (the model-based SE;
  ``SE`` is then the robust one that ``z_value`` / ``p_value`` use).
* ``"hazard_ratios"`` (CoxSolution) -- one row per covariate; columns
  ``hazard_ratio``, ``inverse_hazard_ratio``, ``lower``, ``upper`` (the
  ``conf_level`` interval on the hazard-ratio scale).
* ``"groups"`` (LogRankSolution) -- one row per group label; columns ``n``,
  ``observed``, ``expected``, ``chisq_contribution`` (``(O-E)^2/E``, 0 when
  ``E == 0``).
* ``"tests"`` (CoxZphSolution) -- one row per covariate plus ``"GLOBAL"``;
  columns ``chisq``, ``df``, ``p_value``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.survival._cox_zph import CoxZphSolution
    from pystatistics.survival._km_strata import StratifiedKMSolution
    from pystatistics.survival._solution_cox import CoxSolution
    from pystatistics.survival._solution_discrete import DiscreteTimeSolution
    from pystatistics.survival._solution_km import KMSolution
    from pystatistics.survival._solution_logrank import LogRankSolution

_KM_ROWS_SHOWN = 20
_KM_COLUMNS = ("time", "n_risk", "n_events", "survival", "SE", "lower", "upper")


def _covariate_names(sol: Any) -> tuple[str, ...]:
    p = len(sol.coefficients)
    return tuple(sol._names or tuple(f"x{i}" for i in range(p)))


def _optional_float(x: Any) -> float | None:
    return float(x) if x is not None else None


# ------------------------------------------------------------- Kaplan-Meier

def km_summary(sol: KMSolution) -> Summary:
    m = len(sol.time)
    tables = {
        "survival": SummaryTable(
            "Survival", tuple(str(i + 1) for i in range(m)), _KM_COLUMNS,
            np.column_stack([sol.time, sol.n_risk, sol.n_events, sol.survival,
                             sol.se, sol.ci_lower, sol.ci_upper]).reshape(m, 7)),
    }
    fit = {
        "n_observations": int(sol.n_observations),
        "n_events_total": int(sol.n_events_total),
        "median_survival": _optional_float(sol.median_survival),
        "conf_level": float(sol.conf_level),
        "conf_type": str(sol.conf_type),
        "backend": sol.backend_name,
    }
    return Summary(_render_km(fit, tables), tables, fit)


def _render_km(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    median = fit["median_survival"]
    median_str = f"{median:.4g}" if median is not None else "NA"
    ci_pct = int(fit["conf_level"] * 100)
    lines = [
        "Call: kaplan_meier()",
        "",
        f"  n={fit['n_observations']}, events={fit['n_events_total']}",
        "",
        f"  median survival = {median_str}",
        "",
        f"  {'time':>8s}  {'n.risk':>8s}  {'n.event':>8s}  "
        f"{'survival':>10s}  {'se':>10s}  "
        f"{'lower ' + str(ci_pct) + '%':>14s}  {'upper ' + str(ci_pct) + '%':>14s}",
    ]
    values = tables["survival"].values
    for t, n_risk, n_ev, surv, se, lo, hi in values[:_KM_ROWS_SHOWN]:
        lines.append(f"  {t:8.4g}  {n_risk:8.0f}  {n_ev:8.0f}  "
                     f"{surv:10.6f}  {se:10.6f}  {lo:10.6f}  {hi:10.6f}")
    m = len(values)
    if m > _KM_ROWS_SHOWN:
        lines.append(f"  ... ({m - _KM_ROWS_SHOWN} more rows)")
    return "\n".join(lines)


def stratified_km_summary(sol: StratifiedKMSolution) -> Summary:
    labels = tuple(str(label) for label in sol.strata)
    curve_summaries = [km.summary() for km in sol.curves.values()]
    tables = {
        "strata": SummaryTable(
            "Strata", labels,
            ("n_observations", "n_events_total", "median_survival"),
            np.array([[s.fit["n_observations"], s.fit["n_events_total"],
                       np.nan if s.fit["median_survival"] is None
                       else s.fit["median_survival"]]
                      for s in curve_summaries]).reshape(len(labels), 3)),
    }
    for label, s in zip(labels, curve_summaries):
        tables[f"survival_{label}"] = s["survival"]
    fit = {"n_strata": int(sol.n_strata)}
    return Summary(
        _render_stratified_km(fit, tables, [str(s) for s in curve_summaries]),
        tables, fit)


def _render_stratified_km(fit: dict[str, Any], tables: dict[str, SummaryTable],
                          curve_texts: list[str]) -> str:
    strata = tables["strata"]
    lines = [f"Call: kaplan_meier(strata=...)  ({fit['n_strata']} strata)", ""]
    for label, (n_obs, n_ev, _), text in zip(strata.rows, strata.values,
                                              curve_texts):
        lines.append(f"── stratum {label} (n={int(n_obs)}, events={int(n_ev)}) ──")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).rstrip()


# --------------------------------------------------------------- log-rank

def logrank_summary(sol: LogRankSolution) -> Summary:
    k = sol.n_groups
    observed = np.asarray(sol.observed, dtype=np.float64)
    expected = np.asarray(sol.expected, dtype=np.float64)
    contribution = np.array([
        (observed[i] - expected[i]) ** 2 / expected[i] if expected[i] > 0 else 0.0
        for i in range(k)])
    tables = {
        "groups": SummaryTable(
            "Groups", tuple(str(sol.group_labels[i]) for i in range(k)),
            ("n", "observed", "expected", "chisq_contribution"),
            np.column_stack([np.asarray(sol.n_per_group, dtype=np.float64)[:k],
                             observed[:k], expected[:k],
                             contribution]).reshape(k, 4)),
    }
    fit = {
        "statistic": float(sol.statistic),
        "df": int(sol.df),
        "p_value": float(sol.p_value),
        "n_groups": int(k),
        "rho": float(sol.rho),
        "backend": sol.backend_name,
    }
    return Summary(_render_logrank(fit, tables), tables, fit)


def _render_logrank(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    groups = tables["groups"]
    lines = [
        "Call: survdiff()",
        "",
        f"  {'':>12s}  {'N':>6s}  {'Observed':>10s}  {'Expected':>10s}  "
        f"{'(O-E)^2/E':>10s}",
    ]
    for label, (n, obs, exp, oe) in zip(groups.rows, groups.values):
        lines.append(f"  {label:>12s}  {n:6.0f}  {obs:10.1f}  {exp:10.1f}  "
                     f"{oe:10.3f}")
    lines += [
        "",
        f"  Chisq= {fit['statistic']:.4f} on {fit['df']} degrees of freedom, "
        f"p= {fit['p_value']:.4g}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------- Cox

def _coefficient_table(sol: Any, extra: dict[str, Any]) -> SummaryTable:
    columns = ("estimate", "SE", "z_value", "p_value", "hazard_ratio", *extra)
    return SummaryTable(
        "Coefficients", _covariate_names(sol), columns,
        np.column_stack([sol.coefficients, sol.standard_errors, sol.z_values,
                         sol.p_values, sol.hazard_ratios, *extra.values()]
                        ).reshape(len(sol.coefficients), len(columns)))


def cox_summary(sol: CoxSolution) -> Summary:
    hr = np.asarray(sol.hazard_ratios, dtype=np.float64)
    ci = np.exp(sol.conf_int)                      # hazard-ratio scale
    extra = {"naive_SE": sol.naive_standard_errors} if sol.robust else {}
    tables = {
        "coefficients": _coefficient_table(sol, extra),
        "hazard_ratios": SummaryTable(
            "Hazard ratios", _covariate_names(sol),
            ("hazard_ratio", "inverse_hazard_ratio", "lower", "upper"),
            np.column_stack([hr, 1.0 / hr, ci[:, 0], ci[:, 1]]
                            ).reshape(len(hr), 4)),
    }
    loglik = sol.loglik
    fit = {
        "n_observations": int(sol.n_observations),
        "n_events": int(sol.n_events),
        "n_strata": int(sol.n_strata),
        "robust": bool(sol.robust),
        "conf_level": float(sol.conf_level),
        "concordance": float(sol.concordance),
        "loglik_null": float(loglik[0]),
        "loglik": float(loglik[1]),
        "lr_statistic": float(2 * (loglik[1] - loglik[0])),
        "lr_df": int(len(sol.coefficients)),
        "ties": str(sol.ties),
        "converged": bool(sol.converged),
        "n_iter": int(sol.n_iter),
        "backend": sol.backend_name,
    }
    return Summary(_render_cox(fit, tables), tables, fit)


def _render_cox(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    coefs = tables["coefficients"]
    names = coefs.rows
    col_w = max(max(len(n) for n in names), 10)
    robust = fit["robust"]
    strata_note = f", {fit['n_strata']} strata" if fit["n_strata"] > 1 else ""
    lines = [
        "Call: coxph()",
        "",
        f"  n= {fit['n_observations']}, "
        f"number of events= {fit['n_events']}{strata_note}",
        "",
    ]
    # When robust, show both the model-based se(coef) and the robust se (as
    # R's summary.coxph does), with z/p from robust.
    header = (f"  {'':{col_w}s}  {'coef':>10s}  {'exp(coef)':>10s}  "
              f"{'se(coef)':>10s}  ")
    if robust:
        header += f"{'robust se':>10s}  "
    header += f"{'z':>10s}  {'Pr(>|z|)':>12s}"
    lines.append(header)
    naive_se = coefs.column("naive_SE") if robust else coefs.column("SE")
    for i, name in enumerate(names):
        coef, se, z, pv, hr = coefs.values[i, :5]
        row = f"  {name:>{col_w}s}  {coef:10.6f}  {hr:10.6f}  {naive_se[i]:10.6f}  "
        if robust:
            row += f"{se:10.6f}  "
        row += f"{z:10.4f}  {pv:12.4g}"
        lines.append(row)

    # HR confidence intervals (like R's summary.coxph), at conf_level.
    lvl = f"{fit['conf_level']:.2f}".lstrip("0")   # e.g. ".95"
    lines += [
        "",
        f"  {'':{col_w}s}  {'exp(coef)':>10s}  {'exp(-coef)':>10s}  "
        f"{'lower ' + lvl:>10s}  {'upper ' + lvl:>10s}",
    ]
    for name, (hr, inv_hr, lo, hi) in zip(names, tables["hazard_ratios"].values):
        lines.append(f"  {name:>{col_w}s}  {hr:10.4f}  {inv_hr:10.4f}  "
                     f"{lo:10.4f}  {hi:10.4f}")
    lines += [
        "",
        f"  Concordance= {fit['concordance']:.4f}",
        f"  Likelihood ratio test= {fit['lr_statistic']:.4f} on {fit['lr_df']} df",
        f"  n= {fit['n_observations']}, number of events= {fit['n_events']}",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------- discrete time

def discrete_summary(sol: DiscreteTimeSolution) -> Summary:
    tables = {"coefficients": _coefficient_table(sol, {})}
    fit = {
        "n_observations": int(sol.n_observations),
        "n_events": int(sol.n_events),
        "n_intervals": int(sol.n_intervals),
        "person_period_n": int(sol.person_period_n),
        "deviance": float(sol.glm_deviance),
        "aic": float(sol.glm_aic),
        "converged": bool(sol.converged),
        "n_iter": int(sol.n_iter),
        "conf_level": float(sol.conf_level),
        "backend": sol.backend_name,
    }
    return Summary(_render_discrete(fit, tables), tables, fit)


def _render_discrete(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    coefs = tables["coefficients"]
    col_w = max(max(len(n) for n in coefs.rows), 10)
    lines = [
        "Call: discrete_time()",
        "",
        f"  n={fit['n_observations']}, events={fit['n_events']}, "
        f"intervals={fit['n_intervals']}, "
        f"person-period rows={fit['person_period_n']}",
        "",
        f"  {'':{col_w}s}  {'coef':>10s}  {'exp(coef)':>10s}  "
        f"{'se(coef)':>10s}  {'z':>10s}  {'Pr(>|z|)':>12s}",
    ]
    for name, (coef, se, z, pv, hr) in zip(coefs.rows, coefs.values):
        lines.append(f"  {name:>{col_w}s}  {coef:10.6f}  {hr:10.6f}  "
                     f"{se:10.6f}  {z:10.4f}  {pv:12.4g}")
    lines += [
        "",
        f"  Deviance: {fit['deviance']:.4f}",
        f"  AIC: {fit['aic']:.4f}",
        f"  Converged: {fit['converged']} ({fit['n_iter']} iterations)",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------- cox.zph

def zph_summary(sol: CoxZphSolution) -> Summary:
    tables = {
        "tests": SummaryTable(
            "Proportional-hazards tests", tuple(sol.row_names),
            ("chisq", "df", "p_value"),
            np.column_stack([sol.chisq, sol.df, sol.p_values])),
    }
    fit = {"transform": str(sol.transform)}
    return Summary(_render_zph(fit, tables), tables, fit)


def _render_zph(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    tests = tables["tests"]
    w = max(10, max(len(nm) for nm in tests.rows))
    lines = [
        f"Proportional-hazards test (transform: {fit['transform']})",
        "",
        f"  {'':{w}s}  {'chisq':>10s}  {'df':>4s}  {'p':>10s}",
    ]
    for nm, (chisq, df, pv) in zip(tests.rows, tests.values):
        lines.append(f"  {nm:>{w}s}  {chisq:10.4f}  {int(df):4d}  {pv:10.4g}")
    return "\n".join(lines)
