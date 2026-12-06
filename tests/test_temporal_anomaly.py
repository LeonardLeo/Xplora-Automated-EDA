import numpy as np
import pandas as pd
import pytest
from xplora_eda import analyse


def test_exact_elapsed_lags():
    frame = pd.DataFrame({"t": pd.to_datetime(["2026-01-01 03:00", "2026-01-01 00:00",
                                             "2026-01-01 01:00", "2026-01-01 04:00"]),
                          "x": [3., 0., 1., 4.]})
    report = analyse(frame, time_column="t", frequency="1h").to_dict()["temporal"]
    assert report["out_of_order"]
    assert report["intervals_longer_than_frequency"] == 1
    assert report["lag_associations"][0]["paired_rows"] == 2
    assert report["lag_associations"][0]["pearson"] is None


def test_duplicate_times_and_invalid_frequency():
    frame = pd.DataFrame({"t": pd.to_datetime(["2026-01-01"]*3), "x": [1, 2, 3]})
    report = analyse(frame, time_column="t", frequency="1h").to_dict()["temporal"]
    assert report["duplicate_timestamp_rows"] == 3
    assert report["lag_associations"] == []
    with pytest.raises(ValueError):
        analyse(frame, time_column="t", frequency="0h")


def test_robust_distance_and_no_mutation():
    frame = pd.DataFrame({"x": [-2., -1., 0., 1., 2., 100.],
                          "y": [-2., 1., 0., -1., 2., 100.], "constant": 1.})
    before = frame.copy()
    r = analyse(frame, anomaly_threshold=3.5).to_dict()["multivariate_screening"]
    assert r["complete_rows"] == 6
    assert r["flagged_rows"] == 1
    pd.testing.assert_frame_equal(frame, before)


def test_multivariate_insufficient_complete_rows():
    frame = pd.DataFrame({"x": [1., 2., 3., np.nan, np.nan, np.nan],
                          "y": [np.nan, np.nan, np.nan, 1., 2., 3.]})
    r = analyse(frame, anomaly_threshold=3.5).to_dict()["multivariate_screening"]
    assert r["complete_rows"] == 0
    assert r["flagged_rows"] is None
