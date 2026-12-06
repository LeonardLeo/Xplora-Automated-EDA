import numpy as np
import pandas as pd
import pytest
from xplora_eda import analyse


def test_task_numeric_class_labels():
    df = pd.DataFrame({"class": [0, 0, 0, 1, 1, 1], "amount": [1, 1, 1, 8, 8, 8],
                       "category": ["a", "a", "a", "b", "b", "b"]})
    target = analyse(df, target="class", task="classification").to_dict()["target"]
    assert target["largest_class_fraction"] == .5
    assert "numeric_associations" not in target
    associations = {r["column"]: r for r in target["associations"]}
    assert associations["amount"]["method"] == "eta_squared"
    assert associations["amount"]["coefficient"] == pytest.approx(1)
    assert associations["category"]["method"] == "bias_corrected_cramers_v"


def test_bounded_relationship_sample_is_deterministic():
    frame = pd.DataFrame({"x": np.arange(100.), "y": np.arange(100.)*2})
    r = analyse(frame, max_relationship_rows=15).to_dict()
    assert r == analyse(frame, max_relationship_rows=15).to_dict()
    assert r["rows"] == 100
    assert r["fields"]["x"]["numeric"]["finite_count"] == 100
    assert r["relationship_rows"] == 15
    assert r["correlations"][0]["paired_rows"] == 15


def test_missing_patterns():
    df = pd.DataFrame({"a": [1, None, None, 4], "b": [None, None, 3, 4]})
    r = analyse(df).to_dict()["missingness"]
    assert r["rows_with_missing"] == 3
    assert r["rows_with_all_missing"] == 1
    assert sum(p["rows"] for p in r["patterns"]) == 4


def test_high_cardinality_skipped():
    df = pd.DataFrame({"target": ["a", "b"]*50, "id": [f"id-{i}" for i in range(100)]})
    r = analyse(df, target="target", task="classification").to_dict()
    assert r["target"]["skipped"] == [{"column": "id", "reason": "high_cardinality"}]
    assert "id-0" not in str(r)


def test_invalid_budget():
    with pytest.raises(ValueError):
        analyse(pd.DataFrame({"x": [1]}), max_relationship_rows=2)
