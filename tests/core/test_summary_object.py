"""The generic Summary / SummaryTable objects in pystatistics.core.summary."""

import numpy as np
import pytest

from pystatistics.core.exceptions import ValidationError
from pystatistics.core.summary import Summary, SummaryTable


def _table():
    return SummaryTable("T", ("a", "b"), ("x", "y"), np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_shape_mismatch_raises():
    with pytest.raises(ValidationError, match="does not match"):
        SummaryTable("T", ("a",), ("x", "y"), np.zeros((2, 2)))


def test_values_are_copied_and_frozen():
    src = np.array([[1.0, 2.0], [3.0, 4.0]])
    t = SummaryTable("T", ("a", "b"), ("x", "y"), src)
    src[0, 0] = 99.0
    assert t.values[0, 0] == 1.0
    with pytest.raises(ValueError):
        t.values[0, 0] = 5.0


def test_column_and_to_dict():
    t = _table()
    np.testing.assert_array_equal(t.column("y"), [2.0, 4.0])
    assert t.to_dict() == {"a": {"x": 1.0, "y": 2.0}, "b": {"x": 3.0, "y": 4.0}}
    with pytest.raises(KeyError, match="columns: x, y"):
        t.column("z")


def test_summary_text_and_access():
    s = Summary("report", {"t": _table()}, {"loglik": -1.5})
    assert str(s) == repr(s) == s.text == "report"
    assert s["t"].title == "T" and s.fit["loglik"] == -1.5
    assert s._repr_html_() == "<pre>report</pre>"
    with pytest.raises(KeyError, match="tables: t"):
        s["missing"]
