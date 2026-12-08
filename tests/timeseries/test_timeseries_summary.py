"""summary() of every time-series result returns a structured Summary."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from pystatistics.core.summary import Summary
from pystatistics.timeseries import (
    acf, adf_test, arima, arima_batch, auto_arima, decompose, ets,
    forecast_arima, forecast_ets,
)


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(3)
    e = rng.normal(size=120)
    y = np.zeros(120)
    for t in range(1, 120):
        y[t] = 0.6 * y[t - 1] + e[t]
    seas = 10 + 3 * np.sin(2 * np.pi * np.arange(120) / 12) + 0.3 * e
    return y, seas


def test_acf_and_stationarity(series):
    y, _ = series
    r = acf(y, max_lag=5)
    s = r.summary()
    assert isinstance(s, Summary)
    t = s["acf"]
    assert t.rows == tuple(str(int(v)) for v in r.lags)
    assert_array_equal(t.column("acf"), r.acf)
    assert_array_equal(t.column("ci_upper"), r.ci_upper)
    assert s.fit["n_observations"] == r.n_obs

    r = adf_test(y)
    s = r.summary()
    assert s.fit["statistic"] == r.statistic and s.fit["p_value"] == r.p_value
    cv = s["critical_values"]
    assert cv.rows == tuple(sorted(r.critical_values))
    assert_array_equal(cv.column("critical_value"),
                       [r.critical_values[k] for k in cv.rows])


def test_arima_and_forecast(series):
    y, _ = series
    r = arima(y, order=(1, 0, 1))
    s = r.summary()
    t = s["coefficients"]
    assert t.rows == ("ar1", "ma1", "intercept")
    assert t.columns == ("estimate", "SE")
    assert_array_equal(t.column("estimate"), [r.ar[0], r.ma[0], r.mean])
    assert_array_equal(t.column("SE"), np.sqrt(np.abs(np.diag(r.vcov[:3, :3]))))
    assert s.fit["aic"] == r.aic and s.fit["model"] == "ARIMA(1,0,1)"

    fc = forecast_arima(r, y, n_ahead=4, conf_level=(0.8, 0.95))
    t = fc.summary()["forecast"]
    assert t.rows == ("1", "2", "3", "4")
    assert t.columns == ("mean", "SE", "lower_80", "upper_80",
                         "lower_95", "upper_95")
    assert_array_equal(t.column("mean"), fc.mean)
    assert_array_equal(t.column("upper_95"), fc.upper[0.95])


def test_ets_and_forecast(series):
    _, seas = series
    r = ets(seas, model="AAA", period=12)
    s = r.summary()
    assert s["smoothing"].rows == ("alpha", "beta", "gamma")
    assert_array_equal(s["smoothing"].column("estimate"),
                       [r.alpha, r.beta, r.gamma])
    st = s["initial_states"]
    assert st.rows[:2] == ("l", "b") and len(st.rows) == 2 + 12
    assert_array_equal(st.values[2:, 0], r.init_season)
    assert s.fit["n_params"] == r.n_params and s.fit["converged"] == r.converged

    fc = forecast_ets(r, n_ahead=3, conf_level=0.9)
    t = fc.summary()["forecast"]
    assert t.columns == ("mean", "lower_90", "upper_90")
    assert_array_equal(t.column("lower_90"), fc.lower[0.9])


def test_auto_arima_batch_decompose(series):
    y, seas = series
    r = auto_arima(y, max_p=2, max_q=2)
    s = r.summary()
    assert s["search"].rows == tuple(str(o) for o, _ in r.search_results)
    assert_array_equal(s["search"].column("ic"),
                       [ic for _, ic in r.search_results])
    assert s.fit["models_fitted"] == r.models_fitted

    b = arima_batch(np.vstack([y, y[::-1]]), order=(1, 0, 0), backend="cpu")
    s = b.summary()
    t = s["series"]
    assert t.rows == ("0", "1")
    assert t.columns == ("ar1", "mean", "sigma2", "converged")
    assert_array_equal(t.column("sigma2"), b.sigma2)
    assert s.fit["n_series"] == 2

    s = decompose(seas, period=12).summary()
    assert isinstance(s, Summary) and s.tables == {}
    assert s.fit["period"] == 12 and s.fit["method"] == "classical"
