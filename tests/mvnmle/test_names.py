"""Variable names on MVNDesign, MVNSolution and the pattern objects."""

import numpy as np
import pandas as pd
import pytest

from pystatistics.core.exceptions import ValidationError
from pystatistics.mvnmle import MVNDesign, analyze_patterns, datasets, mlest


@pytest.fixture
def frame():
    return pd.DataFrame(datasets.apple, columns=["size", "worms"])


class TestDesignNames:
    def test_dataframe_columns_are_kept(self, frame):
        assert MVNDesign.from_array(frame).names == ("size", "worms")

    def test_names_for_array(self):
        assert MVNDesign.from_array(datasets.apple, names=["a", "b"]).names == ("a", "b")

    def test_default_names_are_positional(self):
        assert MVNDesign.from_array(datasets.apple).names == ("x0", "x1")

    def test_matching_names_for_dataframe_are_accepted(self, frame):
        assert MVNDesign.from_array(frame, names=["size", "worms"]).names == ("size", "worms")

    def test_conflicting_names_raise(self, frame):
        with pytest.raises(ValidationError, match="disagree"):
            MVNDesign.from_array(frame, names=["a", "b"])

    def test_wrong_length_raises(self):
        with pytest.raises(ValidationError, match="names has 3 entries"):
            MVNDesign.from_array(datasets.apple, names=["a", "b", "c"])

    def test_duplicate_names_raise(self):
        with pytest.raises(ValidationError, match="unique"):
            MVNDesign.from_array(datasets.apple, names=["a", "a"])

    def test_with_data_keeps_names(self, frame):
        d = MVNDesign.from_array(frame)
        assert d.with_data(d.data * 2.0).names == ("size", "worms")

    def test_with_data_rejects_shape_change(self, frame):
        d = MVNDesign.from_array(frame)
        with pytest.raises(ValidationError, match="shape"):
            d.with_data(d.data[:, :1])


class TestSolutionNames:
    def test_mlest_dataframe(self, frame):
        res = mlest(frame)
        assert res.names == ("size", "worms")
        assert res.to_dict()['names'] == ["size", "worms"]

    def test_mlest_names_argument(self):
        assert mlest(datasets.apple, names=["a", "b"]).names == ("a", "b")

    def test_mlest_names_with_design_raises(self, frame):
        with pytest.raises(ValidationError, match="MVNDesign"):
            mlest(MVNDesign.from_array(frame), names=["a", "b"])

    def test_parameter_names(self, frame):
        assert mlest(frame).parameter_names == (
            "mean[size]", "mean[worms]",
            "var[size]", "cov[worms,size]", "var[worms]",
        )


class TestPatternNames:
    def test_missing_variables_by_name(self, frame):
        pats = analyze_patterns(frame)
        incomplete = [pt for pt in pats if pt.n_missing]
        assert incomplete and all(pt.missing_variables == ("worms",) for pt in incomplete)
        assert all(pt.observed_variables[0] == "size" for pt in pats)

    def test_names_argument_and_default(self):
        pats = analyze_patterns(datasets.apple, names=["s", "w"])
        assert pats[0].variable_names == ("s", "w")
        assert analyze_patterns(datasets.apple)[0].variable_names == ("x0", "x1")

    def test_pattern_names_conflict_raises(self, frame):
        with pytest.raises(ValidationError, match="disagree"):
            analyze_patterns(frame, names=["a", "b"])

    def test_indices_unchanged(self):
        X = np.array([[1.0, np.nan, 3.0], [1.0, 2.0, 3.0], [np.nan, 2.0, 1.0]])
        pats = analyze_patterns(X, names=["a", "b", "c"])
        for pt in pats:
            assert pt.missing_variables == tuple("abc"[j] for j in pt.missing_indices)
