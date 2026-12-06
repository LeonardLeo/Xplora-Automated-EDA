import pandas as pd
import numpy as np
import pytest
from xplora_eda import analyse


@pytest.mark.parametrize("record", ["1,2,3", "1"])
def test_malformed_csv(tmp_path, record):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n" + record + "\n")
    with pytest.raises(ValueError, match="Malformed CSV"):
        analyse(path)


def test_quoted_multiline_csv(tmp_path):
    path = tmp_path / "valid.csv"
    path.write_text('a,b\n"hello,\nworld",2\n')
    assert analyse(path).to_dict()["rows"] == 1


def test_input_budget(tmp_path):
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]})
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    for data in (frame, path):
        with pytest.raises(ValueError, match="budget"):
            analyse(data, max_input_rows=2)
        with pytest.raises(ValueError, match="budget"):
            analyse(data, max_input_cells=5)


def test_full_categorical_target_counts():
    frame = pd.DataFrame({"target": ["a"]*99 + ["b"], "x": range(100)})
    result = analyse(frame, target="target", max_relationship_rows=10).to_dict()
    assert result["target"]["largest_class_fraction"] == .99
    assert result["target"]["smallest_class_count"] == 1


def test_target_kind_guard():
    frame = pd.DataFrame({"target": pd.date_range("2024-01-01", periods=3)})
    with pytest.raises(ValueError, match="Target must"):
        analyse(frame, target="target")
    with pytest.raises(ValueError, match="Regression"):
        analyse(pd.DataFrame({"target": ["a", "b"]}), target="target", task="regression")
