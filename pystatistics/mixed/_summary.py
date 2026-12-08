"""
Summaries of linear, generalized-linear and low-rank (GRM) mixed-model fits.

``LMMSolution.summary()``, ``GLMMSolution.summary()`` and
``GRMSolution.summary()`` return a :class:`~pystatistics.core.summary.Summary`;
each printed report is rendered from the tables and fit statistics below, so
the text and the numbers cannot drift apart.

Tables (``summary[name]``):

* ``"coefficients"`` -- one row per fixed effect; columns ``estimate``, ``SE``,
  then ``df`` (Satterthwaite) and ``t_value`` for an LMM, ``z_value`` for a
  GLMM or GRM model, then ``p_value``.
* ``"random_effects"`` (LMM, GLMM) -- one row per variance component, labelled
  ``"group/name"``; columns ``variance``, ``std_dev``, ``corr`` (NaN when the
  component has no correlation). An LMM adds a final ``"Residual"`` row.
* ``"groups"`` (LMM, GLMM) -- one row per grouping factor; column ``n_groups``
  (the number of levels).
* ``"variance_components"`` (GRM) -- rows ``genetic``, ``residual``; columns
  ``variance``; plus the ``heritability`` and ``variance_ratio`` in ``fit``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable
from pystatistics.mixed.solution import _format_pvalue, _significance_stars

if TYPE_CHECKING:
    from pystatistics.mixed.grm_solution import GRMSolution
    from pystatistics.mixed.solution import GLMMSolution, LMMSolution

_SIGNIF = "Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1"


# --------------------------------------------------------------------- tables

def _coefficient_table(p: Any, stat_column: str, stats: Any,
                       df: Any = None) -> SummaryTable:
    columns = ("estimate", "SE") + (("df",) if df is not None else ()) \
        + (stat_column, "p_value")
    cols = [p.coefficients, p.se] + ([df] if df is not None else []) \
        + [stats, p.p_values]
    return SummaryTable("Fixed effects", tuple(p.coefficient_names), columns,
                        np.column_stack(cols).reshape(len(p.coefficient_names),
                                                      len(columns)))


def _random_effects(p: Any, residual: bool) -> tuple[SummaryTable,
                                                     list[tuple[str, str]]]:
    labels = [(vc.group, vc.name) for vc in p.var_components]
    rows = [f"{g}/{n}" for g, n in labels]
    vals = [[vc.variance, vc.std_dev,
             np.nan if vc.corr is None else vc.corr]
            for vc in p.var_components]
    if residual:
        rows.append("Residual")
        vals.append([p.residual_variance, p.residual_std, np.nan])
    table = SummaryTable("Random effects", tuple(rows),
                         ("variance", "std_dev", "corr"),
                         np.asarray(vals, dtype=float).reshape(len(rows), 3))
    return table, labels


def _groups_table(p: Any) -> SummaryTable:
    names = tuple(p.n_groups)
    return SummaryTable("Groups", names, ("n_groups",),
                        np.array([[p.n_groups[k]] for k in names],
                                 dtype=float).reshape(len(names), 1))


def _common_fit(p: Any, backend: str) -> dict[str, Any]:
    return {
        "n_observations": int(p.n_obs),
        "loglik": float(p.log_likelihood),
        "aic": float(p.aic),
        "bic": float(p.bic),
        "converged": bool(p.converged),
        "n_iter": int(p.n_iter),
        "backend": backend,
    }


# ------------------------------------------------------------------- render

def _re_lines(table: SummaryTable, labels: list[tuple[str, str]],
              with_corr: bool) -> list[str]:
    lines = []
    prev_group = None
    for (group, name), (var, sd, corr) in zip(labels, table.values):
        grp_label = group if group != prev_group else ''
        line = f" {grp_label:<12s} {name:<15s} {var:10.4f} {sd:10.4f}"
        if with_corr:
            corr_str = f'{corr:6.2f}' if not np.isnan(corr) else ''
            line += f" {corr_str}"
        lines.append(line)
        prev_group = group
    return lines


def _group_line(fit: dict[str, Any], groups: SummaryTable) -> str:
    group_parts = ', '.join(f'{name}: {int(n)}'
                            for name, n in zip(groups.rows, groups.values[:, 0]))
    return f"Number of obs: {fit['n_observations']}, groups: {group_parts}"


def _not_converged(fit: dict[str, Any]) -> list[str]:
    return [] if fit["converged"] else ["", "WARNING: Model did not converge"]


# ------------------------------------------------------------------------ LMM

def lmm_summary(sol: LMMSolution) -> Summary:
    p = sol.params
    re_table, labels = _random_effects(p, residual=True)
    tables = {
        "coefficients": _coefficient_table(p, "t_value", p.t_values,
                                           df=p.df_satterthwaite),
        "random_effects": re_table,
        "groups": _groups_table(p),
    }
    fit = {
        "method": 'REML' if p.reml else 'ML',
        **_common_fit(p, sol.backend_name),
        "residual_variance": float(p.residual_variance),
    }
    return Summary(_render_lmm(fit, tables, labels), tables, fit)


def _render_lmm(fit: dict[str, Any], tables: dict[str, SummaryTable],
                labels: list[tuple[str, str]]) -> str:
    re_table = tables["random_effects"]
    n_vc = len(labels)
    resid_var, resid_sd, _ = re_table.values[n_vc]
    lines = [
        f"Linear mixed model fit by {fit['method']}",
        "",
        "Random effects:",
        f" {'Groups':<12s} {'Name':<15s} {'Variance':>10s} "
        f"{'Std.Dev.':>10s} {'Corr':>6s}",
        *_re_lines(re_table, labels, with_corr=True),
        f" {'Residual':<12s} {'':<15s} {resid_var:10.4f} {resid_sd:10.4f}",
        "",
        _group_line(fit, tables["groups"]),
        "",
        "Fixed effects:",
        f" {'':>15s} {'Estimate':>10s} {'Std. Error':>10s} "
        f"{'df':>10s} {'t value':>10s} {'Pr(>|t|)':>10s} {'':>4s}",
    ]
    coef = tables["coefficients"]
    for name, (est, se, df, t, pv) in zip(coef.rows, coef.values):
        lines.append(
            f" {name:>15s} {est:10.4f} {se:10.4f} {df:10.2f} "
            f"{t:10.3f} {_format_pvalue(pv):>10s} {_significance_stars(pv)}"
        )
    lines += [
        "---",
        _SIGNIF,
        "",
        f"{fit['method']} criterion at convergence: {-2 * fit['loglik']:.1f}",
        f"AIC: {fit['aic']:.1f}, BIC: {fit['bic']:.1f}",
        *_not_converged(fit),
    ]
    return '\n'.join(lines)


# ----------------------------------------------------------------------- GLMM

def glmm_summary(sol: GLMMSolution) -> Summary:
    p = sol.params
    re_table, labels = _random_effects(p, residual=False)
    tables = {
        "coefficients": _coefficient_table(p, "z_value", p.z_values),
        "random_effects": re_table,
        "groups": _groups_table(p),
    }
    fit = {
        "family": str(p.family_name),
        "link": str(p.link_name),
        **_common_fit(p, sol.backend_name),
        "deviance": float(p.deviance),
    }
    return Summary(_render_glmm(fit, tables, labels), tables, fit)


def _render_glmm(fit: dict[str, Any], tables: dict[str, SummaryTable],
                 labels: list[tuple[str, str]]) -> str:
    lines = [
        "Generalized linear mixed model fit by ML (Laplace Approximation)",
        f" Family: {fit['family']} ( {fit['link']} )",
        "",
        "Random effects:",
        f" {'Groups':<12s} {'Name':<15s} {'Variance':>10s} {'Std.Dev.':>10s}",
        *_re_lines(tables["random_effects"], labels, with_corr=False),
        "",
        _group_line(fit, tables["groups"]),
        "",
        "Fixed effects:",
        f" {'':>15s} {'Estimate':>10s} {'Std. Error':>10s} "
        f"{'z value':>10s} {'Pr(>|z|)':>10s} {'':>4s}",
    ]
    coef = tables["coefficients"]
    for name, (est, se, z, pv) in zip(coef.rows, coef.values):
        lines.append(
            f" {name:>15s} {est:10.4f} {se:10.4f} "
            f"{z:10.3f} {_format_pvalue(pv):>10s} {_significance_stars(pv)}"
        )
    lines += [
        "---",
        _SIGNIF,
        "",
        f"AIC: {fit['aic']:.1f}, BIC: {fit['bic']:.1f}",
        f"Deviance: {fit['deviance']:.4f}",
        *_not_converged(fit),
    ]
    return '\n'.join(lines)


# ------------------------------------------------------------------------ GRM

def grm_summary(sol: GRMSolution) -> Summary:
    p = sol.params
    tables = {
        "coefficients": _coefficient_table(p, "z_value", p.z_values),
        "variance_components": SummaryTable(
            "Variance components", ("genetic", "residual"), ("variance",),
            np.array([[p.var_genetic], [p.var_residual]], dtype=float)),
    }
    fit = {
        "method": 'REML' if p.reml else 'ML',
        **_common_fit(p, sol.backend_name),
        "rank": int(p.rank),
        "heritability": float(p.heritability),
        "variance_ratio": float(p.variance_ratio),
    }
    return Summary(_render_grm(fit, tables), tables, fit)


def _render_grm(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    var_g, var_e = tables["variance_components"].values[:, 0]
    lines = [
        f"Low-rank / GRM mixed model fit by {fit['method']}",
        f" Backend: {fit['backend']}",
        "",
        "Variance components:",
        f"  {'Genetic (σ²_g)':<20s} {var_g:12.5f}",
        f"  {'Residual (σ²_e)':<20s} {var_e:12.5f}",
        f"  {'Heritability (h²)':<20s} {fit['heritability']:12.5f}",
        "",
        f"Number of obs: {fit['n_observations']}, rank (M): {fit['rank']}",
        "",
        "Fixed effects:",
        f" {'':>15s} {'Estimate':>12s} {'Std. Error':>12s} "
        f"{'z value':>10s} {'Pr(>|z|)':>10s}",
    ]
    coef = tables["coefficients"]
    for name, (est, se, z, pv) in zip(coef.rows, coef.values):
        lines.append(f" {name:>15s} {est:12.5f} {se:12.5f} {z:10.3f} {pv:10.3g}")
    lines += [
        "",
        f"{fit['method']} criterion: {-2 * fit['loglik']:.2f}   "
        f"AIC: {fit['aic']:.2f}  BIC: {fit['bic']:.2f}",
        *_not_converged(fit),
    ]
    return '\n'.join(lines)
