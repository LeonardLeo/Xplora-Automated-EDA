import numpy as np
import pandas as pd
import pytest
from xplora_eda import analyse


def test_pca_collinear_and_target_exclusion():
    x = np.arange(20.)
    frame = pd.DataFrame({"a": x, "b": 2*x, "target": x[::-1]})
    before = frame.copy()
    report = analyse(frame, target="target", pca_components=2)
    pca = report.to_dict()["pca"]
    assert pca["columns"] == ["a", "b"]
    assert pca["components"][0]["explained_variance_fraction"] == pytest.approx(1.)
    assert pca["components"][1]["explained_variance_fraction"] == pytest.approx(0., abs=1e-12)
    assert "Principal components" in report.to_html()
    pd.testing.assert_frame_equal(frame, before)


def test_pca_complete_case_and_budget():
    frame = pd.DataFrame({"a": [1., 2., 3., 4., np.nan], "b": [4., 1., 3., 2., 1.]})
    report = analyse(frame, pca_components=2).to_dict()["pca"]
    assert report["complete_rows"] == 4
    assert sum(c["explained_variance_fraction"] for c in report["components"]) == pytest.approx(1.)
    with pytest.raises(ValueError, match="components"):
        analyse(frame, pca_components=0)


def test_pca_insufficient_overlap():
    frame = pd.DataFrame({"a": [1., 2., 3., np.nan, np.nan, np.nan],
                          "b": [np.nan, np.nan, np.nan, 4., 5., 6.]})
    assert analyse(frame, pca_components=2).to_dict()["pca"]["status"] == "insufficient_data"
