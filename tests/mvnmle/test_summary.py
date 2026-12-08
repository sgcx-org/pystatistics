"""The printed MVN MLE report."""

import numpy as np
import pandas as pd
import pytest

from pystatistics.core.exceptions import ValidationError
from pystatistics.mvnmle import datasets, mlest


@pytest.fixture
def fit():
    cols = [f"v{j}" for j in range(datasets.missvals.shape[1])]
    return mlest(pd.DataFrame(datasets.missvals, columns=cols))


def _correlation_rows(text):
    block = text.split("Correlations:")[1].split("\n\n")[0]
    return [ln for ln in block.splitlines() if " ~ " in ln]


class TestSummary:
    def test_reports_names_and_inference(self, fit):
        text = fit.summary()
        assert "Converged: yes" in text
        for nm in fit.names:
            assert nm in text
        assert "95% CI" in text and "observed information" in text

    def test_default_lists_at_most_ten_correlations(self, fit):
        p = len(fit.names)
        assert len(_correlation_rows(fit.summary())) == min(10, p * (p - 1) // 2)

    def test_truncated_list_says_how_to_see_all(self, fit):
        text = fit.summary(n_correlations=3)
        assert len(_correlation_rows(text)) == 3
        assert "summary(n_correlations=None) lists all" in text

    def test_all_and_none_correlations(self, fit):
        p = len(fit.names)
        assert len(_correlation_rows(fit.summary(n_correlations=None))) == p * (p - 1) // 2
        assert "(none requested)" in fit.summary(n_correlations=0)

    def test_correlations_ordered_by_magnitude(self, fit):
        rs = [abs(float(ln.split()[3])) for ln in _correlation_rows(fit.summary(n_correlations=None))]
        assert rs == sorted(rs, reverse=True)

    @pytest.mark.parametrize("bad", [-1, 2.5, "3"])
    def test_invalid_n_correlations_raises(self, fit, bad):
        with pytest.raises(ValidationError, match="n_correlations"):
            fit.summary(n_correlations=bad)

    def test_non_converged_summary_omits_inference(self):
        with pytest.warns(Warning):
            res = mlest(datasets.missvals, max_iter=2)
        text = res.summary()
        assert "Converged: NO" in text
        assert "omitted" in text and "95% CI" not in text

    def test_single_variable_has_no_correlation_section(self):
        X = np.array([[1.0], [2.0], [4.0], [3.5]])
        assert "Correlations" not in mlest(X).summary()

    def test_conf_level_in_header(self):
        assert "90% CI" in mlest(datasets.apple, conf_level=0.9).summary()

    def test_html_repr(self, fit):
        assert fit._repr_html_().startswith("<pre>")
