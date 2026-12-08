"""
Summary of a GAM fit.

``GAMSolution.summary()`` returns a :class:`~pystatistics.core.summary.Summary`;
its printed report (matching ``mgcv::summary.gam``) is rendered from the tables
and fit statistics below, so the text and the numbers cannot drift apart.

Tables (``summary[name]``):

* ``"coefficients"`` -- one row per parametric coefficient; columns
  ``estimate``, ``SE``, ``z_value`` (known-scale families) or ``t_value``
  (estimated scale, referenced to the residual df), ``p_value``.
* ``"smooth_terms"`` -- one row per smooth term (``"s(x)"``); columns ``edf``,
  ``ref_df``, ``statistic`` (``SmoothInfo.chi_sq``: chi-squared for known-scale
  families, F otherwise -- ``fit["smooth_statistic"]`` names it), ``p_value``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats as sp_stats

from pystatistics.core.summary import Summary, SummaryTable
from pystatistics.regression._formatting import significance_stars

if TYPE_CHECKING:
    from pystatistics.gam.solution import GAMSolution


def build_summary(sol: GAMSolution) -> Summary:
    p = sol.params
    infos = sol._smooth_infos
    names = sol._names
    n_param = infos[0].coef_indices[0] if infos else len(p.coefficients)

    # Formula reconstruction: parametric terms first, then smooths.
    if names:
        param_terms = [nm for nm in names
                       if nm.strip("()") not in ("Intercept", "intercept")]
    else:
        # Unnamed: report the count honestly rather than inventing names.
        param_terms = [f"X[{i}]" for i in range(1, n_param)] if n_param > 1 else []
    pieces = param_terms + [si.term_name for si in infos]
    formula = f"y ~ {' + '.join(pieces)}" if pieces else "y ~ 1"

    # names length is validated against the parametric block in gam();
    # n_param always comes from the model structure, never from names.
    param_names = list(names) if names else [f"B[{i}]" for i in range(n_param)]
    # Known-scale families: z reference; estimated scale: t with the
    # residual df (mgcv's summary.gam convention).
    scale_known = bool(p.dispersion_fixed)
    resid_df = max(p.n_obs - p.total_edf, 1.0)
    rows = []
    for i in range(len(param_names)):
        coef_val = float(p.coefficients[i])
        se = sol._param_se(i)
        z_val = coef_val / se if se > 0 else 0.0
        if scale_known:
            p_val = 2.0 * (1.0 - sp_stats.norm.cdf(abs(z_val)))
        else:
            p_val = 2.0 * float(sp_stats.t.sf(abs(z_val), resid_df))
        rows.append([coef_val, se, z_val, p_val])

    tables = {
        "coefficients": SummaryTable(
            "Parametric coefficients", tuple(param_names),
            ("estimate", "SE", "z_value" if scale_known else "t_value", "p_value"),
            np.asarray(rows, dtype=float).reshape(len(param_names), 4)),
        "smooth_terms": SummaryTable(
            "Approximate significance of smooth terms",
            tuple(si.term_name for si in infos),
            ("edf", "ref_df", "statistic", "p_value"),
            np.asarray([[si.edf, si.ref_df, si.chi_sq, si.p_value]
                        for si in infos], dtype=float).reshape(len(infos), 4)),
    }
    fit = {
        "family": str(p.family_name),
        "link": str(p.link_name),
        "formula": formula,
        "n_observations": int(p.n_obs),
        "dispersion_fixed": scale_known,
        "smooth_statistic": "Chi.sq" if scale_known else "F",
        "r_squared_adj": float(sol.r_squared_adj),
        "deviance_explained": float(sol.deviance_explained),
        "deviance": float(p.deviance),
        "aic": float(p.aic),
        "method": str(p.method),
        "reml_score": None if p.reml_score is None else float(p.reml_score),
        "ubre": float(p.ubre),
        "gcv": float(p.gcv),
        "scale": float(p.scale),
        "total_edf": float(p.total_edf),
        "converged": bool(p.converged),
        "n_iter": int(p.n_iter),
        "backend": sol.backend_name,
    }
    return Summary(_render(fit, tables), tables, fit)


def _p_str(p_val: float) -> str:
    return f"{p_val:.4e}" if p_val >= 1e-4 else "<2e-16"


def _render(fit: dict[str, Any], tables: dict[str, SummaryTable]) -> str:
    stat_label = "z" if fit["dispersion_fixed"] else "t"
    lines = [
        f"Family: {fit['family']}",
        f"Link function: {fit['link']}",
        "",
        f"Formula: {fit['formula']}",
        "",
        "Parametric coefficients:",
        f"{'':>16s} {'Estimate':>10s} {'Std. Error':>10s} "
        f"{stat_label + ' value':>10s} {'Pr(>|' + stat_label + '|)':>10s}",
    ]
    coef = tables["coefficients"]
    for name, (est, se, stat, pv) in zip(coef.rows, coef.values):
        lines.append(f"{name:>16s} {est:10.4f} {se:10.4f} "
                     f"{stat:10.3f} {_p_str(pv):>10s} {significance_stars(pv)}")
    lines += [
        "",
        # mgcv labels the statistic Chi.sq for fixed dispersion, F when it is
        # estimated.
        "Approximate significance of smooth terms:",
        f"{'':>16s} {'edf':>8s} {'Ref.df':>8s} "
        f"{fit['smooth_statistic']:>10s} {'p-value':>10s}",
    ]
    smooth = tables["smooth_terms"]
    for name, (edf, ref_df, stat, pv) in zip(smooth.rows, smooth.values):
        lines.append(f"{name:>16s} {edf:8.3f} {ref_df:8.3f} "
                     f"{stat:10.2f} {_p_str(pv):>10s} {significance_stars(pv)}")
    lines += [
        "",
        f"R-sq.(adj) = {fit['r_squared_adj']:.3f}   "
        f"Deviance explained = {fit['deviance_explained'] * 100.0:.1f}%",
    ]
    tail = f"Scale est. = {fit['scale']:.4g}  n = {fit['n_observations']}"
    if fit["method"] == "REML" and fit["reml_score"] is not None:
        lines.append(f"-REML = {fit['reml_score']:.4g}  {tail}")
    elif fit["dispersion_fixed"]:
        # Known scale: UBRE was the selection criterion (mgcv GCV.Cp).
        lines.append(f"UBRE = {fit['ubre']:.4g}  {tail}")
    else:
        lines.append(f"GCV = {fit['gcv']:.4g}  {tail}")
    return "\n".join(lines)
