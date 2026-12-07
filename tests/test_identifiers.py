import numpy as np
import pandas as pd
from xplora_eda import analyse


def test_identifier_and_copy_coverage():
    data=pd.DataFrame({"account_id":[f"{i:04}" for i in range(40)],"target":[0,1]*20,
                       "copy":[0,1]*10+[None]*20,"boolean":[False,True]*20})
    before=data.copy()
    r=analyse(data,target="target",task="classification",identifier_columns=("account_id","copy","boolean","target")).to_dict()["identifier_screening"]
    fields={x["column"]:x for x in r["fields"]}
    assert set(fields["account_id"]["identifier_signals"])=={"near_unique_observed_values","identifier_like_name","leading_zero_text"}
    assert fields["copy"]["target_copy"]["exact_on_observed_pairs"]
    assert fields["copy"]["target_copy"]["coverage"]==.5
    assert fields["boolean"]["target_copy"]["equal_fraction"]==0
    assert "target" not in fields
    pd.testing.assert_frame_equal(data,before)


def test_low_support_and_privacy():
    data=pd.DataFrame({"private_id":["secret-a","secret-b","secret-c"],"target":[0,1,0]})
    r=analyse(data,target="target",identifier_columns=("private_id",))
    assert r.to_dict()["identifier_screening"]["fields"][0]["target_copy"] is None
    assert "secret-a" not in r.to_json()
    assert "Identifier and target-copy screening" in r.to_html()
