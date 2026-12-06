import numpy as np
import pandas as pd
import pytest
from xplora_eda import analyse


def test_mixed_relationships_and_group_coverage():
    data=pd.DataFrame({"site":["secret-a"]*30+["secret-b"]*30+["small"],
                       "amount":[1.]*30+[5.]*30+[100.],
                       "code":["a"]*30+["b"]*30+["c"],
                       "count":np.arange(61)})
    before=data.copy(deep=True)
    report=analyse(data,mixed_columns=("site","amount","code","count"),
                   subgroup_column="site",subgroup_fields=("amount","count"))
    r=report.to_dict()
    assert len(r["mixed_relationships"]["associations"])==6
    methods={a["method"] for a in r["mixed_relationships"]["associations"]}
    assert methods=={"spearman","eta_squared","bias_corrected_cramers_v"}
    assert r["subgroups"]["covered_rows"]==60
    assert r["subgroups"]["suppressed_small_groups"]==1
    assert [g["fields"][0]["median"] for g in r["subgroups"]["groups"]]==[1.,5.]
    assert "secret-a" not in report.to_json()
    assert "Mixed-type relationships" in report.to_html()
    assert "Subgroup exploration" in report.to_html()
    pd.testing.assert_frame_equal(data,before)


def test_subgroup_missing_and_finite_support():
    data=pd.DataFrame({"g":["a"]*4+[None],"x":[1.,np.inf,np.nan,2.,7.]},index=[1,1,2,2,3])
    result=analyse(data,subgroup_column="g",subgroup_fields=("x",),subgroup_min_rows=3).to_dict()["subgroups"]
    assert result["missing_group_rows"]==1
    assert result["groups"][0]["fields"][0]["finite_rows"]==2
    assert result["groups"][0]["fields"][0]["median"] is None


def test_invalid_exploration_configuration():
    data=pd.DataFrame({"g":["a","b"],"x":[1.,2.]})
    for kwargs in ({"mixed_columns":("x",)},{"mixed_columns":("x","x")},
                   {"subgroup_column":"g"},{"subgroup_column":"g","subgroup_fields":("g",)},
                   {"mixed_columns":("x","unknown")}):
        with pytest.raises(ValueError):
            analyse(data,**kwargs)
