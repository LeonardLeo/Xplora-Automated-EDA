import numpy as np
import pandas as pd
import pytest
from xplora_eda import analyse


def test_separated_mixture_and_wilson_interval():
    rng=np.random.default_rng(42)
    x=np.r_[rng.normal(-5,.4,500),rng.normal(5,.4,500)]
    data=pd.DataFrame({"x":x,"y":[None]*400+[1.]*600})
    before=data.copy(deep=True)
    report=analyse(data,shape_columns=("x",),uncertainty_columns=("y",))
    r=report.to_dict()
    assert r["distribution_shape"]["columns"][0]["persistent_multiple_peaks"] is True
    u=r["missing_uncertainty"]["fields"][0]
    assert u["observed_fraction"]==.4
    assert u["wilson_interval"]==pytest.approx([.3700736381,.4306916825],abs=.001)
    assert "Distribution shape investigation" in report.to_html()
    assert "Missingness uncertainty" in report.to_html()
    pd.testing.assert_frame_equal(data,before)


def test_constant_and_empty_uncertainty():
    frame=pd.DataFrame({"x":[1.]*40})
    r=analyse(frame,shape_columns=("x",),uncertainty_columns=("x",)).to_dict()
    assert r["distribution_shape"]["columns"][0]["persistent_multiple_peaks"] is None
    assert r["missing_uncertainty"]["fields"][0]["wilson_interval"][0]==pytest.approx(0.)
    r=analyse(frame.iloc[:0],uncertainty_columns=("x",)).to_dict()
    assert r["missing_uncertainty"]["fields"][0]["wilson_interval"] is None


def test_shape_limits():
    frame=pd.DataFrame({"x":["a","b"]})
    with pytest.raises(ValueError,match="numeric"):
        analyse(frame,shape_columns=("x",))
    with pytest.raises(ValueError):
        analyse(frame,uncertainty_columns=("x",),uncertainty_confidence=1.)
