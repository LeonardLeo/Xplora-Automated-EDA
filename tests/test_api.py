import json
import numpy as np
import pandas as pd
import pytest
from xplora_eda import analyse


def test_api_nonmutation_and_relationships():
    df = pd.DataFrame({"a": [1, 2, 3, 3], "b": [2, 4, 6, 6], "group": ["x", "y", None, None]})
    copy = df.copy(deep=True)
    r = analyse(df, target="b").to_dict()
    pd.testing.assert_frame_equal(df, copy)
    assert r["duplicate_rows"] == 1 and r["missing_cells"] == 2
    assert r["fields"]["group"]["missing_fraction"] == .5
    assert "top_values" not in r["fields"]["group"]
    assert r["correlations"][0]["coefficient"] == pytest.approx(1)
    assert r["target"]["numeric_associations"][0]["paired_rows"] == 4


def test_missing_infinite_constant_nullable():
    df = pd.DataFrame({"x": [1, np.inf, 2], "y": [4, 4, 4],
                       "z": pd.Series([None, None, None], dtype="Int64"),
                       "flag": pd.Series([True, False, None], dtype="boolean")})
    r = analyse(df).to_dict()
    assert r["fields"]["x"]["numeric"]["nonfinite_count"] == 1
    assert r["fields"]["x"]["numeric"]["mean"] == 1.5
    assert "all_missing" in r["fields"]["z"]["flags"]
    assert r["fields"]["flag"]["kind"] == "boolean"
    assert r["correlations"] == []


def test_empty():
    assert analyse(pd.DataFrame({"a": []})).to_dict()["rows"] == 0
    assert analyse(pd.DataFrame(index=range(3))).to_dict()["columns"] == 0


def test_csv_duplicate_headers(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("a,a\n1,2\n")
    with pytest.raises(ValueError, match="Duplicate"):
        analyse(path)


def test_bad_inputs():
    with pytest.raises(ValueError, match="unique"):
        analyse(pd.DataFrame([[1, 2]], columns=["a", "a"]))
    with pytest.raises(ValueError, match="nested"):
        analyse(pd.DataFrame({"a": [[1], [2]]}))
    with pytest.raises(ValueError, match="Target"):
        analyse(pd.DataFrame({"a": [1]}), target="b")
    with pytest.raises(ValueError):
        analyse(pd.DataFrame(), max_correlation_columns=0)


def test_target_imbalance_and_privacy():
    df = pd.DataFrame({"target": ["sensitive-a", "sensitive-a", "sensitive-b", None]})
    r = analyse(df, target="target")
    assert r.to_dict()["target"]["largest_class_fraction"] == pytest.approx(2/3)
    assert "sensitive-a" not in r.to_json()
    assert "sensitive-a" in analyse(df, include_values=True).to_json()


def test_datetime_and_outliers():
    df = pd.DataFrame({"when": pd.date_range("2020-01-01", periods=5, tz="UTC"),
                       "amount": [1, 2, 3, 4, 100]})
    r = analyse(df).to_dict()
    assert r["fields"]["when"]["kind"] == "datetime"
    assert r["fields"]["amount"]["numeric"]["iqr_outliers"] == 1


def test_pairwise_support_and_limit():
    df = pd.DataFrame({"a": [1, 2, 3, None], "b": [1, 3, 2, 4], "c": [2, 4, 6, 8]})
    r = analyse(df, max_correlation_columns=2).to_dict()
    assert r["correlation_columns"] == ["a", "b"]
    assert all(p["paired_rows"] == 3 for p in r["correlations"])


def test_export_and_html_escaping(tmp_path):
    r = analyse(pd.DataFrame({"<script>alert(1)</script>": [1, 2, 3]}))
    path = tmp_path / "report.json"
    html = tmp_path / "report.html"
    r.to_json(path)
    content = r.to_html(html)
    assert json.loads(path.read_text())["rows"] == 3
    assert "<script>" not in content and "&lt;script&gt;" in content
    assert html.read_text(encoding="utf-8") == content
