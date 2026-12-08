import numpy as np
import pandas as pd
import pytest
from xplora_eda import analyse


def test_pooled_and_group_direction_reversal():
    x=np.r_[np.arange(30),100+np.arange(30)]
    y=np.r_[np.arange(30)[::-1],100+np.arange(30)[::-1]]
    data=pd.DataFrame({"x":x,"y":y,"site":["secret-a"]*30+["secret-b"]*30})
    result=analyse(data,stratified_pairs=(("x","y"),),stratified_group="site")
    r=result.to_dict()["stratified_relationships"][0]
    assert r["pooled"]["spearman"]>.4
    assert r["opposite_direction_groups"]==2
    assert all(g["spearman"]==pytest.approx(-1.) for g in r["groups"])
    assert r["covered_rows"]==60
    assert "secret-a" not in result.to_json()
    assert "Stratified relationships" in result.to_html()


def test_stratified_missing_and_small_groups():
    data=pd.DataFrame({"x":[1.,2.,3.,4.,5.,np.inf],"y":[1.,2.,3.,4.,5.,6.],"g":["a","a","a","b",None,"b"]})
    r=analyse(data,stratified_pairs=(("x","y"),),stratified_group="g",stratified_min_pairs=3).to_dict()["stratified_relationships"][0]
    assert r["pooled"]["paired_rows"]==4
    assert r["covered_rows"]==3
    assert r["excluded_missing_group_pairs"]==1
    assert r["excluded_nonfinite_pairs"]==1
