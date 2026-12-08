import pandas as pd
import pytest
from xplora_eda import analyse


def test_groups_keep_overlapping_timestamps_separate():
    frame = pd.DataFrame({"station": ["secret-a"]*6 + ["secret-b"]*6,
                          "time": list(pd.date_range("2026-01-01", periods=6, freq="h"))*2,
                          "energy": [1., 2., 3., 1., 2., 3.]*2})
    r = analyse(frame, time_column="time", group_column="station", frequency="1h",
                seasonal_lags=(3,), max_lags=1)
    result = r.to_dict()["temporal"]
    assert result["groups_analysed"] == 2
    for item in result["groups"]:
        d = item["diagnostics"]
        assert d["duplicate_timestamp_rows"] == 0
        assert d["lag_associations"][1]["seasonal_candidate"]
        assert d["lag_associations"][1]["paired_rows"] == 3
        assert d["lag_associations"][1]["pearson"] == pytest.approx(1.)
    assert "secret-a" not in r.to_json()
    assert analyse(frame, time_column="time", group_column="station", frequency="1h",
                   include_values=True).to_dict()["temporal"]["groups"][0]["group_value"] == "secret-a"


def test_group_budget_and_missing_group_rows():
    frame = pd.DataFrame({"group": ["a", "a", "b", None],
                          "time": pd.date_range("2026-01-01", periods=4, freq="h"),
                          "value": [1., 2., 3., 4.]})
    result = analyse(frame, time_column="time", group_column="group", frequency="1h",
                     max_time_groups=1).to_dict()["temporal"]
    assert result["total_groups"] == 2
    assert result["rows_analysed"] == 2
    assert result["missing_group_rows"] == 1


def test_grouped_empty_and_lag_validation():
    frame = pd.DataFrame({"time": pd.Series([], dtype="datetime64[ns]"),
                          "group": pd.Series([], dtype=str), "value": pd.Series([], dtype=float)})
    result = analyse(frame, time_column="time", group_column="group", frequency="1h").to_dict()["temporal"]
    assert result["groups"] == []
    with pytest.raises(ValueError, match="seasonal_lags"):
        analyse(frame, time_column="time", seasonal_lags=(24,))
    with pytest.raises(ValueError, match="seasonal lags"):
        analyse(frame, time_column="time", frequency="1h", seasonal_lags=(0,))
