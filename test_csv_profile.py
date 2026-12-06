import pandas as pd
import numpy as np
import pytest
from csv_profile import profile


def test_counts_and_correlation():
    frame = pd.DataFrame({"x": [1, 2, 3, 3], "y": [2, 4, 6, 6],
                          "group": ["a", "b", None, None]})
    result = profile(frame)
    assert result["rows"] == 4
    assert result["duplicate_rows"] == 1
    assert result["missing_cells"] == 2
    assert result["fields"]["group"]["missing_fraction"] == .5
    assert result["correlations"][0]["pearson"] == pytest.approx(1)
    assert result["correlations"][0]["paired_rows"] == 4


def test_nonfinite_and_constant():
    frame = pd.DataFrame({"x": [1, np.inf, 2], "y": [4, 4, 4]})
    result = profile(frame)
    assert result["fields"]["x"]["nonfinite"] == 1
    assert result["fields"]["x"]["numeric"]["mean"] == 1.5
    assert result["correlations"] == []


def test_empty_and_invalid_top():
    assert profile(pd.DataFrame({"x": []}))["rows"] == 0
    with pytest.raises(ValueError):
        profile(pd.DataFrame(), top=0)
