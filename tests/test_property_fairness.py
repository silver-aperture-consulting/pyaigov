"""Property-based tests for fairness metrics using hypothesis.

Properties verified:
- demographic_parity never crashes on valid inputs
- ratio is always in [0.0, 1.0] or None (single group)
- passes is consistent with ratio vs threshold
- disparate_impact four_fifths_rule matches ratio >= 0.8
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from pyaigov.fairness import demographic_parity, disparate_impact

# Strategy: arrays of 0/1 with length 10-100
binary_array = arrays(dtype=np.int64, shape=st.integers(10, 100), elements=st.sampled_from([0, 1]))

# Strategy: group labels with 2-4 groups
group_labels = st.integers(10, 100).flatmap(
    lambda n: arrays(dtype="U1", shape=n, elements=st.sampled_from(["A", "B", "C", "D"]))
)


@given(data=st.data())
@settings(max_examples=100)
def test_demographic_parity_never_crashes(data: st.DataObject) -> None:
    """demographic_parity must return a result for any valid input shape."""
    n = data.draw(st.integers(10, 50))
    y_true = data.draw(arrays(dtype=np.int64, shape=n, elements=st.sampled_from([0, 1])))
    y_pred = data.draw(arrays(dtype=np.int64, shape=n, elements=st.sampled_from([0, 1])))
    groups = data.draw(arrays(dtype="U1", shape=n, elements=st.sampled_from(["A", "B", "C"])))
    result = demographic_parity(y_true, y_pred, groups)
    assert result.threshold == 0.8


@given(data=st.data())
@settings(max_examples=100)
def test_demographic_parity_ratio_in_range(data: st.DataObject) -> None:
    """ratio is in [0.0, 1.0] when multiple groups exist, None for single group."""
    n = data.draw(st.integers(10, 50))
    y_true = data.draw(arrays(dtype=np.int64, shape=n, elements=st.sampled_from([0, 1])))
    y_pred = data.draw(arrays(dtype=np.int64, shape=n, elements=st.sampled_from([0, 1])))
    groups = data.draw(arrays(dtype="U1", shape=n, elements=st.sampled_from(["A", "B"])))
    result = demographic_parity(y_true, y_pred, groups)
    if result.ratio is not None:
        assert 0.0 <= result.ratio <= 1.0


@given(data=st.data())
@settings(max_examples=100)
def test_demographic_parity_passes_consistent(data: st.DataObject) -> None:
    """passes must agree with ratio >= threshold when ratio is not None."""
    n = data.draw(st.integers(10, 50))
    y_true = data.draw(arrays(dtype=np.int64, shape=n, elements=st.sampled_from([0, 1])))
    y_pred = data.draw(arrays(dtype=np.int64, shape=n, elements=st.sampled_from([0, 1])))
    groups = data.draw(arrays(dtype="U1", shape=n, elements=st.sampled_from(["A", "B"])))
    threshold = data.draw(st.floats(min_value=0.1, max_value=1.0))
    result = demographic_parity(y_true, y_pred, groups, threshold=threshold)
    if result.ratio is not None and result.passes is not None:
        assert result.passes == (result.ratio >= threshold)


@given(data=st.data())
@settings(max_examples=100)
def test_disparate_impact_four_fifths_rule(data: st.DataObject) -> None:
    """four_fifths_rule must equal ratio >= 0.8."""
    n = data.draw(st.integers(10, 50))
    y_pred = data.draw(arrays(dtype=np.int64, shape=n, elements=st.sampled_from([0, 1])))
    groups = data.draw(arrays(dtype="U1", shape=n, elements=st.sampled_from(["X", "Y"])))
    result = disparate_impact(y_pred, groups)
    if result.ratio is not None:
        assert result.four_fifths_rule == (result.ratio >= 0.8)
