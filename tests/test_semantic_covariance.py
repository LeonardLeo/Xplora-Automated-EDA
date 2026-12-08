import numpy as np
import pandas as pd
from xplora_eda import analyse


def test_semantic_suggestions_not_conversions():
    frame = pd.DataFrame({"code": ["001", "002", "003"], "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
                          "numbers": ["2.1", "3.4", "5"], "truth": ["true", "false", "yes"],
                          "invalid": ["2026-02-30", "2026-01-01", "2026-01-02"]})
    before = frame.copy(deep=True)
    r = analyse(frame).to_dict()["fields"]
    assert r["code"]["semantic"]["suggestion"] == "possible_identifier"
    assert r["date"]["semantic"]["suggestion"] == "iso_date_text"
    assert r["numbers"]["semantic"]["suggestion"] == "numeric_text"
    assert r["truth"]["semantic"]["suggestion"] == "boolean_text"
    assert r["invalid"]["semantic"]["suggestion"] == "date_text_needs_review"
    pd.testing.assert_frame_equal(frame, before)


def test_covariance_screen_correlated_departure():
    rng = np.random.default_rng(42)
    x = rng.normal(size=300)
    y = x + rng.normal(0, .06, 300)
    frame = pd.DataFrame({"x": np.r_[x, 3.], "y": np.r_[y, -3.]})
    before = frame.copy()
    r = analyse(frame, covariance_threshold=4.).to_dict()["covariance_screening"]
    assert r["reference_rows"] > 250
    assert r["flagged_rows"] >= 1
    pd.testing.assert_frame_equal(frame, before)


def test_covariance_screen_insufficient_reference():
    frame = pd.DataFrame({"x": [1., 2., 3.], "y": [3., 2., 1.]})
    assert analyse(frame, covariance_threshold=4.).to_dict()["covariance_screening"]["flagged_rows"] is None
