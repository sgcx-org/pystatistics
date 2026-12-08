"""
Summaries of ANOVA, repeated-measures ANOVA, Levene and post-hoc results.

``AnovaSolution.summary()``, ``AnovaRMSolution.summary()``,
``LeveneSolution.summary()`` and ``PostHocSolution.summary()`` return a
:class:`~pystatistics.core.summary.Summary`; each printed report is rendered
from the tables and fit statistics below, so the text and the numbers cannot
drift apart.

Tables (``summary[name]``):

* ``"anova"`` (AnovaSolution) -- one row per term plus ``Residuals``; columns
  ``df``, ``sum_sq``, ``mean_sq``, ``f_value``, ``p_value``. The residual row
  has NaN ``f_value`` / ``p_value``.
* ``"effect_sizes"`` (AnovaSolution) -- one row per term; columns
  ``eta_squared``, ``partial_eta_squared``.
* ``"anova"`` (AnovaRMSolution) -- one row per source; columns ``df``,
  ``sum_sq``, ``mean_sq``, ``f_value``, ``p_value``, ``gg_p_value``,
  ``hf_p_value`` (Greenhouse-Geisser / Huynh-Feldt corrected). Missing
  entries are NaN.
* ``"sphericity"`` (AnovaRMSolution) -- one row per within-subjects factor
  with more than two levels (may be empty); columns ``mauchly_w``,
  ``p_value``, ``gg_epsilon``, ``hf_epsilon``.
* ``"comparisons"`` (PostHocSolution) -- one row per comparison, labelled
  ``"<group2>-<group1>"``; columns ``diff``, ``lower``, ``upper``, ``p_value``.

LeveneSolution has no tables: its numbers are all scalars in ``fit``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.anova.solution import (
        AnovaRMSolution,
        AnovaSolution,
        LeveneSolution,
        PostHocSolution,
    )

_RULE = 72
_SIGNIF = "Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1"
_POSTHOC_TITLES = {
    'tukey': "Tukey HSD",
    'bonferroni': "Bonferroni Pairwise Comparisons",
    'dunnett': "Dunnett's Test",
    'games-howell': "Games-Howell (unequal variances)",
}


def _nan(x: float | None) -> float:
    return np.nan if x is None else float(x)


def _stars(p: float) -> str:
    if np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.1:
        return "."
    return ""


# ---------------------------------------------------------------- AnovaSolution

def anova_summary(sol: AnovaSolution) -> Summary:
    terms = tuple(sol.eta_squared)
    tables = {
        "anova": SummaryTable(
            "Analysis of Variance Table",
            tuple(row.term for row in sol.table),
            ("df", "sum_sq", "mean_sq", "f_value", "p_value"),
            np.array([[row.df, row.sum_sq, row.mean_sq, _nan(row.f_value),
                       _nan(row.p_value)] for row in sol.table],
                     dtype=np.float64).reshape(len(sol.table), 5),
        ),
        "effect_sizes": SummaryTable(
            "Effect sizes", terms, ("eta_squared", "partial_eta_squared"),
            np.array([[sol.eta_squared[t],
                       sol.partial_eta_squared.get(t, sol.eta_squared[t])]
                      for t in terms], dtype=np.float64).reshape(len(terms), 2),
        ),
    }
    fit = {
        "ss_type": int(sol.ss_type),
        "n_observations": int(sol.n_obs),
        "grand_mean": float(sol.grand_mean),
        "residual_df": int(sol.residual_df),
        "residual_ss": float(sol.residual_ss),
        "residual_ms": float(sol.residual_ms),
    }
    return Summary(_render_anova(fit, tables), tables, fit)


def _render_anova(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    lines = [
        f"Analysis of Variance Table (Type {fit['ss_type']} SS)",
        "=" * _RULE,
        f"Observations: {fit['n_observations']}",
        "",
        f"{'Source':<20} {'Df':>6} {'Sum Sq':>14} {'Mean Sq':>14} "
        f"{'F value':>10} {'Pr(>F)':>12}",
        "-" * _RULE,
    ]
    for term, (df, ss, ms, f, p) in zip(tables["anova"].rows,
                                        tables["anova"].values):
        line = f"{term:<20} {int(df):>6} {ss:>14.4f} {ms:>14.4f}"
        if not np.isnan(f):
            line += f" {f:>10.4f} {p:>12.4e} {_stars(p)}"
        lines.append(line)
    lines += ["-" * _RULE, _SIGNIF]

    effects = tables["effect_sizes"]
    if effects.rows:
        lines += ["", "Effect sizes:"]
        for term, (eta, partial) in zip(effects.rows, effects.values):
            lines.append(
                f"  {term}: eta^2 = {eta:.4f}, partial eta^2 = {partial:.4f}")
    return "\n".join(lines)


# -------------------------------------------------------------- AnovaRMSolution

def anova_rm_summary(sol: AnovaRMSolution) -> Summary:
    tables = {
        "anova": SummaryTable(
            "Repeated-Measures ANOVA",
            tuple(row.term for row in sol.table),
            ("df", "sum_sq", "mean_sq", "f_value", "p_value", "gg_p_value",
             "hf_p_value"),
            np.array([[row.df, row.sum_sq, row.mean_sq, _nan(row.f_value),
                       _nan(row.p_value), _nan(row.gg_p_value),
                       _nan(row.hf_p_value)] for row in sol.table],
                     dtype=np.float64).reshape(len(sol.table), 7),
        ),
        "sphericity": SummaryTable(
            "Mauchly's Test of Sphericity",
            tuple(s.factor for s in sol.sphericity),
            ("mauchly_w", "p_value", "gg_epsilon", "hf_epsilon"),
            np.array([[s.mauchly_w, s.p_value, s.gg_epsilon, s.hf_epsilon]
                      for s in sol.sphericity],
                     dtype=np.float64).reshape(len(sol.sphericity), 4),
        ),
    }
    fit = {
        "n_subjects": int(sol.n_subjects),
        "n_observations": int(sol.n_obs),
        "correction": sol.correction,
    }
    return Summary(_render_anova_rm(fit, tables), tables, fit)


def _render_anova_rm(fit: dict[str, Any],
                     tables: dict[str, SummaryTable]) -> str:
    anova = tables["anova"]
    lines = [
        "Repeated-Measures ANOVA",
        "=" * _RULE,
        f"Subjects: {fit['n_subjects']}",
        f"Observations: {fit['n_observations']}",
        f"Correction: {fit['correction']}",
        "",
        f"{'Source':<20} {'Df':>8} {'Sum Sq':>14} {'Mean Sq':>14} "
        f"{'F':>10} {'p':>12}",
        "-" * _RULE,
    ]
    for term, (df, ss, ms, f, p, _, _) in zip(anova.rows, anova.values):
        line = f"{term:<20} {df:>8.2f} {ss:>14.4f} {ms:>14.4f}"
        if not np.isnan(f):
            line += f" {f:>10.4f} {p:>12.4e} {_stars(p)}"
        lines.append(line)

    sph = tables["sphericity"]
    if sph.rows:
        lines += ["", "Mauchly's Test of Sphericity:",
                  f"  {'Factor':<16} {'W':>8} {'p':>12} {'GG eps':>10} "
                  f"{'HF eps':>10}"]
        for factor, (w, p, gg, hf) in zip(sph.rows, sph.values):
            lines.append(f"  {factor:<16} {w:>8.4f} {p:>12.4e} {gg:>10.4f} "
                         f"{hf:>10.4f}")
        lines += ["", "Corrected p-values:"]
        for term, row in zip(anova.rows, anova.values):
            gg_p, hf_p = row[5], row[6]
            if not np.isnan(gg_p):
                lines.append(f"  {term}: GG p = {gg_p:.4e}, HF p = {hf_p:.4e}")
    return "\n".join(lines)


# --------------------------------------------------------------- LeveneSolution

def levene_summary(sol: LeveneSolution) -> Summary:
    fit = {
        "method": ("Brown-Forsythe" if sol.location == 'median'
                   else "Levene"),
        "location": sol.location,
        "f_value": float(sol.f_value),
        "df_between": int(sol.df_between),
        "df_within": int(sol.df_within),
        "p_value": float(sol.p_value),
    }
    lines = [
        f"{fit['method']} Test for Homogeneity of Variances",
        "=" * 50,
        f"F({fit['df_between']}, {fit['df_within']}) = {fit['f_value']:.4f}, "
        f"p = {fit['p_value']:.4e}",
        "",
        f"Location: {fit['location']}",
    ]
    return Summary("\n".join(lines), {}, fit)


# -------------------------------------------------------------- PostHocSolution

def posthoc_summary(sol: PostHocSolution) -> Summary:
    comps = sol.comparisons
    tables = {
        "comparisons": SummaryTable(
            "Comparisons", tuple(f"{c.group2}-{c.group1}" for c in comps),
            ("diff", "lower", "upper", "p_value"),
            np.array([[c.diff, c.ci_lower, c.ci_upper, c.p_value]
                      for c in comps], dtype=np.float64).reshape(len(comps), 4),
        ),
    }
    fit = {
        "method": sol.method,
        "factor": sol.factor,
        "conf_level": float(sol.conf_level),
    }
    return Summary(_render_posthoc(fit, tables), tables, fit)


def _render_posthoc(fit: dict[str, Any],
                    tables: dict[str, SummaryTable]) -> str:
    lines = [
        _POSTHOC_TITLES.get(fit["method"], fit["method"]),
        "=" * _RULE,
        f"Factor: {fit['factor']}",
        f"Confidence level: {fit['conf_level']:.0%}",
        "",
        f"{'Comparison':<25} {'diff':>10} {'lwr':>12} {'upr':>12} {'p adj':>12}",
        "-" * _RULE,
    ]
    table = tables["comparisons"]
    for label, (diff, lo, hi, p) in zip(table.rows, table.values):
        lines.append(f"{label:<25} {diff:>10.4f} {lo:>12.4f} {hi:>12.4f} "
                     f"{p:>12.4e} {_stars(p)}")
    lines.append("-" * _RULE)
    return "\n".join(lines)
