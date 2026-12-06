import pandas as pd
import numpy as np
import pytest
from xplora_eda import analyse, inspect_csv


def test_stream_exact_counts_and_quoted_fields(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text('a;b\n1;"a;\nb"\ninf;NA\n;3\n', encoding="utf-8")
    r = inspect_csv(path, separator=";", missing_tokens=("", "NA"))
    assert r["rows"] == 3
    assert r["missing_cells"] == 2
    assert r["fields"]["a"]["finite_numeric_tokens"] == 1
    assert r["fields"]["a"]["nonfinite_numeric_tokens"] == 1
    assert r["fields"]["b"]["other_tokens"] == 1


def test_stream_limits(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2,3\n")
    with pytest.raises(ValueError, match="Malformed"):
        inspect_csv(path)
    with pytest.raises(ValueError, match="header"):
        inspect_csv(path, max_columns=1)


def test_anomaly_does_not_modify_infinities():
    frame = pd.DataFrame({"x": [1., 2., 3., np.inf], "y": [1., 3., 2., 4.]})
    before = frame.copy()
    report = analyse(frame, anomaly_threshold=3.5).to_dict()
    pd.testing.assert_frame_equal(frame, before)
    assert report["missing_cells"] == 0
    assert report["settings"]["anomaly_threshold"] == 3.5
