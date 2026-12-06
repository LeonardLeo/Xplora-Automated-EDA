import numpy as np
import pandas as pd
import pytest
from xplora_eda import analyse


def test_systematic_missingness_and_overlap():
    frame = pd.DataFrame({"income": [np.nan]*40+[20.]*60,
                          "balance":[np.nan]*40+[10.]*60,
                          "site":["private-A"]*40+["private-B"]*60,
                          "number":[0.]*40+[1.]*60})
    original=frame.copy(deep=True)
    report=analyse(frame,missing_investigation=True)
    item=report.to_dict()["missing_investigation"]["fields"][0]
    assert item["column"]=="income" and item["missing_fraction"]==.4
    assert item["co_missing"][0]["jaccard"]==1.
    associations={a["column"]:a for a in item["observed_associations"]}
    assert associations["site"]["coefficient"]>.95
    assert associations["number"]["coefficient"]==pytest.approx(1.)
    assert "private-A" not in report.to_json()
    assert "Missingness investigation" in report.to_html()
    pd.testing.assert_frame_equal(frame,original)


def test_insufficient_support_and_budget():
    data=pd.DataFrame({"a":[None,1,2,3,4],"b":[1,2,3,4,5],"c":[1,None,2,3,4]})
    r=analyse(data,missing_investigation=True,missing_max_fields=1).to_dict()["missing_investigation"]
    assert r["eligible_missing_fields"]==2 and r["investigated_fields"]==1
    assert not r["fields"][0]["observed_associations"]
    assert r["fields"][0]["skipped"]
    with pytest.raises(ValueError):
        analyse(data,missing_investigation=True,missing_max_fields=0)


def test_empty_sample():
    r=analyse(pd.DataFrame({"a":pd.Series([],dtype=float)}),missing_investigation=True).to_dict()
    assert r["missing_investigation"]["fields"]==[]
