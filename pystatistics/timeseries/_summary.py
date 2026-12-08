"""
Summaries of time-series results.

Every ``summary()`` in :mod:`pystatistics.timeseries` returns a
:class:`~pystatistics.core.summary.Summary`; each printed report is rendered
from the tables and the ``fit`` dict below, so the text and the numbers cannot
drift apart.

Tables (``summary[name]``):

* ``"acf"`` (ACFSolution) -- one row per lag (``"0"``, ``"1"``, ...); columns
  ``acf``, ``ci_lower``, ``ci_upper``.
* ``"critical_values"`` (StationaritySolution) -- one row per significance
  level (``"1%"``, ...), sorted by label; column ``critical_value``. Empty
  (0 rows) when the test reports no critical values.
* ``"forecast"`` (ETSForecast, ARIMAForecast) -- one row per horizon
  (``"1"``, ``"2"``, ...); columns ``mean``, ``SE`` (ARIMA only), then
  ``lower_<pct>``, ``upper_<pct>`` per confidence level, ascending
  (``<pct>`` is the level in whole percent, as the report labels it).
* ``"coefficients"`` (ARIMASolution) -- one row per coefficient (``ar1``,
  ``ma1``, ``sar1``, ``sma1``, ``intercept``, regressors); columns
  ``estimate``, ``SE``. Empty for a model with no coefficients.
* ``"smoothing"`` (ETSSolution) -- rows ``alpha`` and whichever of ``beta``,
  ``gamma``, ``phi`` the model has; column ``estimate``.
* ``"initial_states"`` (ETSSolution) -- rows ``l``, ``b`` (trended models),
  ``s1`` .. ``sm`` (seasonal models); column ``estimate``.
* ``"search"`` (AutoARIMASolution) -- one row per model tried, labelled by its
  order as printed; column ``ic`` (``inf`` for a failed fit).
* ``"series"`` (ARMABatchSolution) -- one row per series (``"0"`` .. ``"K-1"``,
  the row index of ``Y``); columns ``ar1`` .. ``arp``, ``ma1`` .. ``maq``,
  ``mean`` (when fitted), ``sigma2``, ``converged`` (1.0 / 0.0). A failed
  series is NaN in every estimate column.

DecompositionSolution has no table: its report is scalars only (``fit``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pystatistics.core.summary import Summary, SummaryTable

if TYPE_CHECKING:
    from pystatistics.timeseries._arima_batch import ARMABatchSolution
    from pystatistics.timeseries._arima_forecast import ARIMAForecast
    from pystatistics.timeseries._arima_order import AutoARIMASolution
    from pystatistics.timeseries._arima_solution import ARIMASolution
    from pystatistics.timeseries._common import (
        ACFSolution, StationaritySolution,
    )
    from pystatistics.timeseries._decomposition import DecompositionSolution
    from pystatistics.timeseries._ets_forecast import ETSForecast
    from pystatistics.timeseries._ets_result import ETSSolution


def _column(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


# ----------------------------------------------------------------------- ACF

def acf_summary(sol: ACFSolution) -> Summary:
    lags = tuple(str(int(v)) for v in sol.lags)
    tables = {"acf": SummaryTable(
        "Autocorrelations", lags, ("acf", "ci_lower", "ci_upper"),
        np.column_stack([sol.acf, sol.ci_lower, sol.ci_upper]))}
    fit = {
        "kind": sol.kind,
        "n_observations": int(sol.n_obs),
        "max_lag": int(sol.lags[-1]),
        "conf_level": float(sol.conf_level),
    }
    label = ("Autocorrelation" if fit["kind"] == "correlation"
             else "Partial Autocorrelation")
    lines = [
        f"{label} Function",
        f"  Observations: {fit['n_observations']}",
        f"  Max lag:      {fit['max_lag']}",
        f"  Conf. level:  {fit['conf_level']}",
        "",
        "  Lag    ACF",
        "  ---    -------",
    ]
    table = tables["acf"]
    for lag, value in zip(table.rows, table.column("acf")):
        lines.append(f"  {int(lag):>3}    {value:>8.4f}")
    return Summary("\n".join(lines), tables, fit)


# -------------------------------------------------------------- stationarity

def stationarity_summary(sol: StationaritySolution) -> Summary:
    cv = sorted((sol.critical_values or {}).items())
    tables = {"critical_values": SummaryTable(
        "Critical values", tuple(level for level, _ in cv), ("critical_value",),
        _column([value for _, value in cv]) if cv else np.empty((0, 1)))}
    fit = {
        "method": sol.method,
        "statistic": float(sol.statistic),
        "p_value": float(sol.p_value),
        "alternative": sol.alternative,
        "n_lags": int(sol.n_lags),
        "n_observations": int(sol.n_obs),
    }
    pv = fit["p_value"]
    # KPSS p-values are interpolated in a table and truncated at its ends.
    if "KPSS" in fit["method"] and pv <= 0.01:
        p_str = "< 0.01"
    elif "KPSS" in fit["method"] and pv >= 0.10:
        p_str = "> 0.10"
    else:
        p_str = f"{pv:.4f}"
    lines = [
        fit["method"],
        "",
        f"  Test statistic:  {fit['statistic']:.4f}",
        f"  p-value:         {p_str}",
        f"  Alternative:     {fit['alternative']}",
        f"  Lags used:       {fit['n_lags']}",
        f"  Observations:    {fit['n_observations']}",
    ]
    if sol.critical_values is not None:
        lines += ["", "  Critical values:"]
        table = tables["critical_values"]
        for level, value in zip(table.rows, table.column("critical_value")):
            lines.append(f"    {level:>5s}  {value:.4f}")
    return Summary("\n".join(lines), tables, fit)


# ------------------------------------------------------------- decomposition

def decomposition_summary(sol: DecompositionSolution) -> Summary:
    valid = ~np.isnan(sol.residual)
    fit = {
        "method": sol.method,
        "kind": sol.kind,
        "period": int(sol.period),
        "n_observations": len(sol.observed),
        "n_trend_nan": int(np.sum(np.isnan(sol.trend))),
        "residual_std": (float(np.std(sol.residual[valid]))
                         if np.any(valid) else None),
    }
    lines = [
        f"Time Series Decomposition ({fit['method']})",
        f"  Type:           {fit['kind']}",
        f"  Period:         {fit['period']}",
        f"  Observations:   {fit['n_observations']}",
        f"  Trend NaNs:     {fit['n_trend_nan']}",
    ]
    if fit["residual_std"] is not None:
        lines.append(f"  Residual std:   {fit['residual_std']:.6f}")
    return Summary("\n".join(lines), {}, fit)


# ----------------------------------------------------------------- forecasts

def _pct(level: float) -> int:
    return round(level * 100)


def _forecast_table(fc: Any, with_se: bool) -> SummaryTable:
    levels = sorted(fc.lower.keys())
    columns = ["mean"] + (["SE"] if with_se else [])
    values = [fc.mean] + ([fc.se] if with_se else [])
    for lv in levels:
        columns += [f"lower_{_pct(lv)}", f"upper_{_pct(lv)}"]
        values += [fc.lower[lv], fc.upper[lv]]
    rows = tuple(str(i + 1) for i in range(fc.n_ahead))
    return SummaryTable("Forecasts", rows, tuple(columns),
                        np.column_stack([np.asarray(v)[:fc.n_ahead]
                                         for v in values]))


def _render_forecast(model: str, table: SummaryTable) -> str:
    header = "  h    Forecast"
    widths = []
    for col in table.columns[1:]:
        if col == "SE":
            header += "        SE"
            widths.append(10)
        else:
            bound, pct = col.split("_")
            header += f"  {'Lo' if bound == 'lower' else 'Hi'} {pct}"
            widths.append(8)
    lines = [f"Forecasts from {model}", "", header, "  " + "-" * (len(header) - 2)]
    for h, row in zip(table.rows, table.values):
        parts = [f"  {int(h):>3}", f"  {row[0]:>10.4f}"]
        parts += [f"  {v:>{w}.4f}" for v, w in zip(row[1:], widths)]
        lines.append("".join(parts))
    return "\n".join(lines)


def ets_forecast_summary(fc: ETSForecast) -> Summary:
    tables = {"forecast": _forecast_table(fc, with_se=False)}
    fit = {"model": fc.model.name, "n_ahead": int(fc.n_ahead)}
    return Summary(_render_forecast(fit["model"], tables["forecast"]),
                   tables, fit)


def arima_forecast_summary(fc: ARIMAForecast) -> Summary:
    tables = {"forecast": _forecast_table(fc, with_se=True)}
    fit = {"model": f"ARIMA{fc.order}", "n_ahead": int(fc.n_ahead)}
    return Summary(_render_forecast(fit["model"], tables["forecast"]),
                   tables, fit)


# --------------------------------------------------------------------- ARIMA

def arima_summary(sol: ARIMASolution) -> Summary:
    p, d, q = sol.order
    if sol.seasonal_order is not None:
        sp, sd, sq, m = sol.seasonal_order
        model = f"ARIMA({p},{d},{q})({sp},{sd},{sq})[{m}]"
    else:
        model = f"ARIMA({p},{d},{q})"
    names, coefs = sol._collect_coef_names_values()
    k = len(coefs)
    se = np.sqrt(np.abs(np.diag(sol.vcov[:k, :k]))) if k else np.empty(0)
    tables = {"coefficients": SummaryTable(
        "Coefficients", tuple(names), ("estimate", "SE"),
        np.column_stack([coefs, se]) if k else np.empty((0, 2)))}
    fit = {
        "model": model,
        "method": sol.method,
        "n_observations": int(sol.n_obs),
        "n_used": int(sol.n_used),
        "sigma2": float(sol.sigma2),
        "loglik": float(sol.log_likelihood),
        "aic": float(sol.aic),
        "aicc": float(sol.aicc),
        "bic": float(sol.bic),
        "converged": bool(sol.converged),
        "n_iter": int(sol.n_iter),
    }
    lines = [fit["model"], ""]
    table = tables["coefficients"]
    if table.rows:
        cw = max(10, max(len(n) for n in table.rows) + 2)
        lines += [
            "Coefficients:",
            "".join(f"{n:>{cw}}" for n in table.rows),
            "".join(f"{c:>{cw}.4f}" for c in table.column("estimate")),
            "s.e." + "".join(f"{s:>{cw}.4f}" for s in table.column("SE")),
            "",
        ]
    lines += [
        f"sigma^2 = {fit['sigma2']:.4f}:  "
        f"log likelihood = {fit['loglik']:.2f}",
        f"AIC={fit['aic']:.2f}   AICc={fit['aicc']:.2f}   BIC={fit['bic']:.2f}",
    ]
    return Summary("\n".join(lines), tables, fit)


def auto_arima_summary(sol: AutoARIMASolution) -> Summary:
    tables = {"search": SummaryTable(
        "Search history", tuple(str(order) for order, _ in sol.search_results),
        ("ic",),
        _column([ic for _, ic in sol.search_results]) if sol.search_results
        else np.empty((0, 1)))}
    fit = {
        "best_order": str(sol.best_order),
        "best_seasonal": (str(sol.best_seasonal)
                          if sol.best_seasonal is not None else None),
        "best_aic": float(sol.best_aic),
        "models_fitted": int(sol.models_fitted),
    }
    lines = ["Auto ARIMA Search Results", "=" * 40,
             f"Best model: ARIMA{fit['best_order']}"]
    if fit["best_seasonal"] is not None:
        lines.append(f"Seasonal:   {fit['best_seasonal']}")
    lines += [f"Best IC:    {fit['best_aic']:.4f}",
              f"Models fitted: {fit['models_fitted']}",
              "",
              "Search history (order, IC):"]
    table = tables["search"]
    for order, ic_val in zip(table.rows, table.column("ic")):
        tag = " *" if ic_val == fit["best_aic"] else ""
        lines.append(f"  {order}  {ic_val:.4f}{tag}")
    return Summary("\n".join(lines), tables, fit)


def arima_batch_summary(sol: ARMABatchSolution) -> Summary:
    p, d, q = sol.order
    columns = ([f"ar{i + 1}" for i in range(p)]
               + [f"ma{i + 1}" for i in range(q)])
    values = [np.asarray(sol.ar).reshape(sol.n_series, p),
              np.asarray(sol.ma).reshape(sol.n_series, q)]
    if sol.mean is not None:
        columns.append("mean")
        values.append(_column(sol.mean))
    columns += ["sigma2", "converged"]
    values += [_column(sol.sigma2),
               _column(np.asarray(sol.converged, dtype=np.float64))]
    tables = {"series": SummaryTable(
        "Per-series estimates", tuple(str(i) for i in range(sol.n_series)),
        tuple(columns), np.hstack(values))}
    table = tables["series"]
    sigma2 = table.column("sigma2")
    fit = {
        "model": f"ARIMA({p},{d},{q})",
        "method": sol.method,
        "n_series": int(sol.n_series),
        "n_used": int(sol.n_used),
        "n_converged": int(np.sum(table.column("converged"))),
        "n_failed": int(np.sum(np.isnan(sigma2))),
        "n_iter": int(sol.n_iter),
    }
    k = fit["n_series"]
    lines = [
        f"Batched {fit['model']} — {k} series",
        "=" * 56,
        f"Fitter: {fit['method']}",
        f"Observations per series (after differencing): {fit['n_used']}",
        f"Converged: {fit['n_converged']}/{k}",
    ]
    if fit["n_failed"] > 0:
        lines.append(f"Failed: {fit['n_failed']}/{k} (estimates NaN)")
    # nan-aware aggregation: failed rows are NaN by contract and must not
    # blank the whole summary. A partial-failure solution always has >= 1
    # finite row (all-failed raises instead).
    lines += [
        "",
        f"sigma^2  mean={float(np.nanmean(sigma2)):.4g}  "
        f"min={float(np.nanmin(sigma2)):.4g}  "
        f"max={float(np.nanmax(sigma2)):.4g}",
    ]
    for col, label in (("ar1", "AR[1]"), ("ma1", "MA[1]")):
        if col in table.columns:
            lines.append(f"{label}    mean="
                         f"{float(np.nanmean(table.column(col))):.4f}  "
                         f"(across series)")
    return Summary("\n".join(lines), tables, fit)


# ----------------------------------------------------------------------- ETS

def ets_summary(sol: ETSSolution) -> Summary:
    smoothing = [("alpha", sol.alpha), ("beta", sol.beta),
                 ("gamma", sol.gamma), ("phi", sol.phi)]
    smoothing = [(n, v) for n, v in smoothing if v is not None]
    states = [("l", sol.init_level), ("b", sol.init_trend)]
    states = [(n, v) for n, v in states if v is not None]
    if sol.init_season is not None:
        states += [(f"s{i + 1}", v) for i, v in enumerate(sol.init_season)]
    tables = {
        "smoothing": SummaryTable(
            "Smoothing parameters", tuple(n for n, _ in smoothing),
            ("estimate",), _column([v for _, v in smoothing])),
        "initial_states": SummaryTable(
            "Initial states", tuple(n for n, _ in states), ("estimate",),
            _column([v for _, v in states])),
    }
    fit = {
        "model": sol.spec.name,
        "loglik": float(sol.log_likelihood),
        "aic": float(sol.aic),
        "aicc": float(sol.aicc),
        "bic": float(sol.bic),
        "mse": float(sol.mse),
        "mae": float(sol.mae),
        "n_observations": int(sol.n_obs),
        "n_params": int(sol.n_params),
        "converged": bool(sol.converged),
    }
    lines = [fit["model"], "", "  Smoothing parameters:"]
    sm = tables["smoothing"]
    for name, value in zip(sm.rows, sm.column("estimate")):
        lines.append(f"    {name:<5} = {value:.4f}")
    lines += ["", "  Initial states:"]
    st = tables["initial_states"]
    season = []
    for name, value in zip(st.rows, st.column("estimate")):
        if name.startswith("s"):
            season.append(value)
        else:
            lines.append(f"    {name} = {value:.4f}")
    if season:
        lines.append(f"    s = [{', '.join(f'{v:.4f}' for v in season)}]")
    lines += [
        "",
        # The report labels the in-sample MSE as sigma^2 (as R's ets print).
        f"  sigma^2: {fit['mse']:.4f}",
        "",
        f"  Log-likelihood: {fit['loglik']:.2f}",
        f"  AIC:  {fit['aic']:.2f}",
        f"  AICc: {fit['aicc']:.2f}",
        f"  BIC:  {fit['bic']:.2f}",
        "",
        f"  MSE: {fit['mse']:.4f}",
        f"  MAE: {fit['mae']:.4f}",
        f"  n = {fit['n_observations']}, k = {fit['n_params']}",
        f"  Converged: {fit['converged']}",
    ]
    return Summary("\n".join(lines), tables, fit)
