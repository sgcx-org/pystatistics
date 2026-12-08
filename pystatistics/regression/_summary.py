"""
Summaries of linear and generalized-linear fits and deviance tables.

``LinearSolution.summary()``, ``GLMSolution.summary()`` and
``DevianceTable.summary()`` return a :class:`~pystatistics.core.summary.Summary`;
each printed report is rendered from the tables below, so the text and the
numbers cannot drift apart.

Tables (``summary[name]``):

* ``"coefficients"`` (LM, GLM) -- one row per coefficient; columns
  ``estimate``, ``SE``, ``t_value`` (``z_value`` for a GLM with fixed
  dispersion), ``p_value``. An aliased coefficient is a row of NaN.
* ``"residuals"`` (LM) -- one row, the residual quantiles ``min``, ``1Q``,
  ``median``, ``3Q``, ``max``.
* ``"deviance"`` (DevianceTable) -- one row per term; columns ``df``,
  ``deviance``, ``resid_df``, ``resid_deviance`` and, with a test, ``statistic``
  and ``p_value``; ``drop1`` adds ``AIC``. Missing entries are NaN.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable
from pystatistics.regression._formatting import significance_stars

if TYPE_CHECKING:
    from pystatistics.regression._analysis import DevianceTable
    from pystatistics.regression._glm import GLMSolution
    from pystatistics.regression._linear import LinearSolution

_RULE = 72
_SIGNIF = "Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1"
_QUANTILES = ("min", "1Q", "median", "3Q", "max")


def _names(sol: Any) -> tuple[str, ...]:
    p = len(sol.coefficients)
    return tuple(sol._names or tuple(f"B[{i}]" for i in range(p)))


def _coefficient_table(sol: Any, stat_column: str, stats: Any) -> SummaryTable:
    return SummaryTable(
        "Coefficients", _names(sol), ("estimate", "SE", stat_column, "p_value"),
        np.column_stack([sol.coefficients, sol.standard_errors, stats,
                         sol.p_values]),
    )


def _timing(sol: Any) -> float | None:
    return float(sol.timing.get("total_seconds", 0)) if sol.timing else None


def _coefficient_lines(table: SummaryTable, stat_header: str, p_header: str,
                       aliased: bool) -> list[str]:
    col_w = max(max(len(n) for n in table.rows) + 2, 15)
    lines = [
        "Coefficients:",
        "-" * _RULE,
        f"  {'':<{col_w}s} {'Estimate':>14s} {'Std.Error':>12s} "
        f"{stat_header:>10s} {p_header:>12s}",
        "-" * _RULE,
    ]
    for name, (coef, se, stat, pv) in zip(table.rows, table.values):
        if aliased and np.isnan(coef):
            lines.append(f"  {name:<{col_w}s} (aliased)")
            continue
        se_str = f"{se:12.6f}" if not np.isnan(se) else "         NA"
        stat_str = f"{stat:10.3f}" if not np.isnan(stat) else "        NA"
        pv_str = f"{pv:12.4e}" if not np.isnan(pv) else "          NA"
        lines.append(f"  {name:<{col_w}s} {coef:14.6f} {se_str} {stat_str} "
                     f"{pv_str} {significance_stars(pv)}")
    lines += ["-" * _RULE, _SIGNIF]
    return lines


def _footer(fit: dict[str, Any]) -> list[str]:
    lines = [f"Backend: {fit['backend']}"]
    if fit["time_seconds"] is not None:
        lines.append(f"Time: {fit['time_seconds']:.4f}s")
    return lines


# ------------------------------------------------------------------------ LM

def linear_summary(sol: LinearSolution) -> Summary:
    tables = {
        "coefficients": _coefficient_table(sol, "t_value", sol.t_values),
        "residuals": SummaryTable(
            "Residuals", ("residuals",), _QUANTILES,
            np.quantile(sol.residuals, [0.0, 0.25, 0.5, 0.75, 1.0])[None, :]),
    }
    df_model = sol.rank - 1
    f_stat = f_pval = None
    if df_model > 0 and sol.df_residual > 0 and sol.tss > 0:
        from scipy import stats as sp_stats
        f_stat = float((sol.r_squared / df_model)
                       / ((1.0 - sol.r_squared) / sol.df_residual))
        f_pval = float(sp_stats.f.sf(f_stat, df_model, sol.df_residual))
    fit = {
        "n_observations": int(sol._design.n),
        "n_predictors": int(sol._design.p),
        "rank": int(sol.rank),
        "residual_std_error": float(sol.residual_std_error),
        "df_residual": int(sol.df_residual),
        "r_squared": float(sol.r_squared),
        "adj_r_squared": float(sol.adjusted_r_squared),
        "f_statistic": f_stat,
        "f_df1": int(df_model) if f_stat is not None else None,
        "f_df2": int(sol.df_residual) if f_stat is not None else None,
        "f_p_value": f_pval,
        "backend": sol.backend_name,
        "time_seconds": _timing(sol),
    }
    return Summary(_render_linear(fit, tables), tables, fit)


def _render_linear(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    rq = tables["residuals"].values[0]
    lines = [
        "Linear Regression Results",
        "=" * _RULE,
        f"Observations: {fit['n_observations']}",
        f"Predictors: {fit['n_predictors']}",
        f"Rank: {fit['rank']}",
        "",
        "Residuals:",
        f"  {'Min':>10s} {'1Q':>10s} {'Median':>10s} {'3Q':>10s} {'Max':>10s}",
        f"  {rq[0]:10.4f} {rq[1]:10.4f} {rq[2]:10.4f} {rq[3]:10.4f} {rq[4]:10.4f}",
        "",
        *_coefficient_lines(tables["coefficients"], "t value", "Pr(>|t|)",
                            aliased=True),
        "",
        f"Residual standard error: {fit['residual_std_error']:.4f} on "
        f"{fit['df_residual']} degrees of freedom",
        f"Multiple R-squared: {fit['r_squared']:.6f},  "
        f"Adjusted R-squared: {fit['adj_r_squared']:.6f}",
    ]
    if fit["f_statistic"] is not None:
        lines.append(f"F-statistic: {fit['f_statistic']:.2f} on {fit['f_df1']} and "
                     f"{fit['f_df2']} DF,  "
                     f"p-value: {fit['f_p_value']:.4e}")
    return "\n".join(lines + _footer(fit))


# ----------------------------------------------------------------------- GLM

def glm_summary(sol: GLMSolution) -> Summary:
    stat_column = "z_value" if sol._uses_z_test else "t_value"
    tables = {"coefficients": _coefficient_table(sol, stat_column, sol.z_values)}
    fit = {
        "family": sol.family_name,
        "link": sol.link_name,
        "n_observations": int(sol._design.n),
        "n_predictors": int(sol._design.p),
        "converged": bool(sol.converged),
        "n_iter": int(sol.n_iter),
        "deviance": float(sol.deviance),
        "null_deviance": float(sol.null_deviance),
        "aic": float(sol.aic),
        "dispersion": float(sol.dispersion),
        "backend": sol.backend_name,
        "time_seconds": _timing(sol),
    }
    return Summary(_render_glm(fit, tables), tables, fit)


def _render_glm(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    coef = tables["coefficients"]
    z = "z_value" in coef.columns
    lines = [
        "GLM Results",
        "=" * _RULE,
        f"Family: {fit['family']} ({fit['link']} link)",
        f"Observations: {fit['n_observations']}",
        f"Predictors: {fit['n_predictors']}",
        f"Converged: {fit['converged']} ({fit['n_iter']} iterations)",
        "",
        f"Deviance: {fit['deviance']:.4f}  (Null: {fit['null_deviance']:.4f})",
        f"AIC: {fit['aic']:.4f}",
        f"Dispersion: {fit['dispersion']:.6f}",
        "",
        *_coefficient_lines(coef, "z value" if z else "t value",
                            "Pr(>|z|)" if z else "Pr(>|t|)", aliased=False),
    ]
    return "\n".join(lines + _footer(fit))


# ------------------------------------------------------------ deviance table

_DEVIANCE_HEAD = {
    "sequential": "Analysis of Deviance Table (Type I, sequential)",
    "comparison": "Analysis of Deviance Table (model comparison)",
    "drop1": "Single-term deletions (drop1)",
}


def deviance_summary(table: DevianceTable) -> Summary:
    def num(v: Any) -> float:
        return np.nan if v is None else float(v)

    columns = ["df", "deviance", "resid_df", "resid_deviance"]
    if table.test:
        columns += ["statistic", "p_value"]
    has_aic = any(r.aic is not None for r in table.rows)
    if has_aic:
        columns.append("AIC")
    values = []
    for r in table.rows:
        row = [num(r.df), num(r.deviance), num(r.resid_df), num(r.resid_deviance)]
        if table.test:
            row += [num(r.statistic), num(r.p_value)]
        if has_aic:
            row.append(num(r.aic))
        values.append(row)
    tables = {"deviance": SummaryTable(
        _DEVIANCE_HEAD[table.kind], tuple(r.term for r in table.rows),
        tuple(columns), np.array(values, dtype=np.float64).reshape(
            len(table.rows), len(columns)))}
    fit = {"kind": table.kind, "test": table.test}
    return Summary(_render_deviance(fit, tables), tables, fit)


def _render_deviance(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    t = tables["deviance"]
    test = fit["test"]
    # R-style display label for the test column header; the stored ``test``
    # token is lowercase ('chisq'/'lrt'/'f'), but the header keeps R's
    # capitalization ("Pr(>Chisq)" / "Pr(>F)").
    disp = {"chisq": "Chisq", "lrt": "Chisq", "f": "F"}.get(test, test or "")
    lines = [t.title, "=" * 74,
             f"{'Term':<22}{'Df':>5}{'Deviance':>12}{'Resid.Df':>10}{'Resid.Dev':>12}"
             + (f"{'Stat':>10}{'Pr(>' + disp + ')':>10}" if test else "")]
    for term, row in zip(t.rows, t.values):
        df, dev, rdf, rdev = row[:4]
        df_s = "" if np.isnan(df) else f"{int(df):>5d}"
        dev_s = "" if np.isnan(dev) else f"{dev:>12.4f}"
        line = f"{term:<22}{df_s:>5}{dev_s:>12}{int(rdf):>10d}{rdev:>12.4f}"
        if test:
            stat, p = row[4], row[5]
            line += ("" if np.isnan(stat) else f"{stat:>10.4f}")
            line += ("" if np.isnan(p) else f"{p:>10.4g}")
        lines.append(line)
    return "\n".join(lines)
