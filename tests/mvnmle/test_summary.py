"""The MVN MLE summary object and its printed report."""

import numpy as np
import pandas as pd
import pytest

from pystatistics.core.exceptions import ValidationError
from pystatistics.core.summary import Summary, SummaryTable
from pystatistics.mvnmle import datasets, mlest


@pytest.fixture
def fit():
    cols = [f"v{j}" for j in range(datasets.missvals.shape[1])]
    return mlest(pd.DataFrame(datasets.missvals, columns=cols))


def _correlation_rows(summary):
    block = str(summary).split("Correlations:")[1].split("\n\n")[0]
    return [ln for ln in block.splitlines() if " ~ " in ln]


class TestSummaryObject:
    def test_returns_summary_with_three_tables(self, fit):
        s = fit.summary()
        assert isinstance(s, Summary)
        assert set(s.tables) == {"means", "sds", "correlations"}
        assert all(isinstance(t, SummaryTable) for t in s.tables.values())

    def test_variable_tables_match_solution(self, fit):
        s = fit.summary()
        for name, est, se, ci in [("means", fit.muhat, fit.standard_errors, fit.conf_int),
                                  ("sds", fit.standard_deviations, fit.sd_standard_errors,
                                   fit.sd_conf_int)]:
            t = s[name]
            assert t.rows == fit.names
            assert t.columns == ("estimate", "SE", "lower", "upper")
            np.testing.assert_array_equal(t.column("estimate"), est)
            np.testing.assert_array_equal(t.column("SE"), se)
            np.testing.assert_array_equal(t.values[:, 2:], ci)

    def test_correlation_table_holds_every_pair_sorted(self, fit):
        p = len(fit.names)
        t = fit.summary(n_correlations=2)["correlations"]
        assert len(t.rows) == p * (p - 1) // 2
        r = t.column("r")
        assert list(np.abs(r)) == sorted(np.abs(r), reverse=True)
        a, b = t.rows[0].split(" ~ ")
        i, j = fit.names.index(a), fit.names.index(b)
        assert r[0] == fit.correlation_matrix[i, j]
        assert t.column("SE")[0] == fit.correlation_standard_errors[i, j]

    def test_fit_statistics(self, fit):
        f = fit.summary().fit
        assert f["loglik"] == fit.loglik and f["aic"] == fit.aic and f["bic"] == fit.bic
        assert f["converged"] is True and f["n_iter"] == fit.n_iter
        assert f["n_observations"] == datasets.missvals.shape[0]
        assert f["n_variables"] == len(fit.names) and f["conf_level"] == 0.95

    def test_is_read_only(self, fit):
        s = fit.summary()
        with pytest.raises(TypeError):
            s.tables["extra"] = s["means"]
        with pytest.raises(TypeError):
            s.fit["loglik"] = 0.0
        with pytest.raises(ValueError):
            s["means"].values[0, 0] = 0.0

    def test_unknown_table_names_the_available_ones(self, fit):
        with pytest.raises(KeyError, match="means"):
            fit.summary()["coefficients"]

    def test_to_dataframe_and_to_dict(self, fit):
        t = fit.summary()["means"]
        df = t.to_dataframe()
        assert list(df.index) == list(fit.names)
        assert df.loc[fit.names[0], "SE"] == t.to_dict()[fit.names[0]]["SE"]

    def test_str_repr_and_html_show_the_report(self, fit):
        s = fit.summary()
        assert str(s) == repr(s) == s.text
        assert s._repr_html_().startswith("<pre>")
        assert fit._repr_html_().startswith("<pre>Multivariate normal")


class TestReport:
    def test_reports_names_and_inference(self, fit):
        text = str(fit.summary())
        assert "Converged: yes" in text
        for nm in fit.names:
            assert nm in text
        assert "95% CI" in text and "observed information" in text

    def test_default_lists_at_most_ten_correlations(self, fit):
        p = len(fit.names)
        assert len(_correlation_rows(fit.summary())) == min(10, p * (p - 1) // 2)

    def test_truncated_list_says_how_to_see_all(self, fit):
        s = fit.summary(n_correlations=3)
        assert len(_correlation_rows(s)) == 3
        assert "summary(n_correlations=None) lists all" in str(s)

    def test_all_and_none_correlations(self, fit):
        p = len(fit.names)
        assert len(_correlation_rows(fit.summary(n_correlations=None))) == p * (p - 1) // 2
        assert "(none requested)" in str(fit.summary(n_correlations=0))

    def test_printed_correlations_follow_the_table(self, fit):
        s = fit.summary(n_correlations=None)
        printed = [ln.split()[0] + " ~ " + ln.split()[2] for ln in _correlation_rows(s)]
        assert printed == list(s["correlations"].rows)

    @pytest.mark.parametrize("bad", [-1, 2.5, "3", True])
    def test_invalid_n_correlations_raises(self, fit, bad):
        with pytest.raises(ValidationError, match="n_correlations"):
            fit.summary(n_correlations=bad)

    def test_non_converged_summary_omits_inference(self):
        with pytest.warns(Warning):
            res = mlest(datasets.missvals, max_iter=2)
        s = res.summary()
        assert "Converged: NO" in str(s)
        assert "omitted" in str(s) and "95% CI" not in str(s)
        assert s["means"].columns == ("estimate",)
        assert s["correlations"].columns == ("r",)
        assert s.fit["converged"] is False

    def test_single_variable_has_no_correlation_section(self):
        X = np.array([[1.0], [2.0], [4.0], [3.5]])
        s = mlest(X).summary()
        assert "Correlations" not in str(s)
        assert len(s["correlations"].rows) == 0

    def test_conf_level_in_header(self):
        s = mlest(datasets.apple, conf_level=0.9).summary()
        assert "90% CI" in str(s) and s.fit["conf_level"] == 0.9
