import numpy as np
import pandas as pd
import pytest
from xplora_eda import analyse


def test_trend_on_irregular_elapsed_grid():
    ticks = np.array([0, 1, 3, 6, 8, 10])
    data = pd.DataFrame({"t": pd.Timestamp("2026-01-01")+pd.to_timedelta(ticks, unit="h"),
                         "y": 10+2*ticks})
    result = analyse(data, time_column="t", frequency="1h", trend=True).to_dict()["temporal"]["trends"][0]
    assert result["slope_per_step"] == pytest.approx(2.)
    assert result["trend_rows"] == 6


def test_phase_profile_and_coverage():
    values = np.tile([1., 3., 5., 3.], 20)
    data = pd.DataFrame({"t": pd.date_range("2026-01-01", periods=len(values), freq="h"), "y": values})
    result = analyse(data, time_column="t", frequency="1h", trend=True,
                     seasonal_lags=(4, 100), max_trend_points=40).to_dict()["temporal"]["trends"][0]
    assert result["trend_rows"] == 40
    assert result["seasonal_profiles"][0]["minimum_phase_count"] == 20
    assert result["seasonal_profiles"][0]["phase_variation_fraction"] > .9
    assert result["seasonal_profiles"][1]["status"] == "insufficient_coverage"


def test_off_grid_and_grouped_trend():
    data = pd.DataFrame({"t": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:30", "2026-01-01 03:00"]),
                         "y": [0., 3., 6.]})
    result = analyse(data, time_column="t", frequency="1h", trend=True, seasonal_lags=(2,)).to_dict()["temporal"]["trends"][0]
    assert result["slope_per_step"] == pytest.approx(2.)
    assert result["seasonal_profiles"] == []
    grouped = pd.concat([data.assign(group="a"), data.assign(group="b")], ignore_index=True)
    report = analyse(grouped, time_column="t", group_column="group", frequency="1h", trend=True).to_dict()
    assert all(g["diagnostics"]["trends"][0]["slope_per_step"] == pytest.approx(2.) for g in report["temporal"]["groups"])


def test_trend_requires_frequency():
    data = pd.DataFrame({"t": pd.date_range("2026-01-01", periods=3), "y": [1., 2., 3.]})
    with pytest.raises(ValueError, match="frequency"):
        analyse(data, time_column="t", trend=True)
