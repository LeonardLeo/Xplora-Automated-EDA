"""Stratified numeric relationships; pooled and within-group effects are distinct."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def stratified_relationship(frame,left,right,group,*,min_pairs=20,max_groups=20,include_values=False):
    if len({left,right,group})!=3 or any(c not in frame for c in (left,right,group)):
        raise ValueError("Specify two numeric fields and a distinct grouping field")
    if type(min_pairs) is not int or min_pairs<3 or type(max_groups) is not int or not 1<=max_groups<=50:
        raise ValueError("Invalid stratified support or group limit")
    x=frame[left].to_numpy(dtype=float,na_value=np.nan)
    y=frame[right].to_numpy(dtype=float,na_value=np.nan)
    finite=np.isfinite(x)&np.isfinite(y)
    def association(mask):
        n=int(mask.sum())
        if n<min_pairs or min(np.unique(x[mask]).size,np.unique(y[mask]).size)<2:
            return {"paired_rows":n,"spearman":None,"status":"insufficient_support_or_variation"}
        value=float(spearmanr(x[mask],y[mask]).statistic)
        return {"paired_rows":n,"spearman":value if np.isfinite(value) else None,"status":"descriptive" if np.isfinite(value) else "undefined"}
    grouped=frame[group].notna().to_numpy()
    mask=finite&grouped
    positions=np.flatnonzero(mask)
    codes,labels=pd.factorize(frame[group].iloc[positions],sort=False)
    counts=np.bincount(codes,minlength=len(labels))
    selected=sorted((i for i in range(len(labels)) if counts[i]>=min_pairs),
                    key=lambda i:(-int(counts[i]),i))[:max_groups]
    pooled=association(mask)
    groups=[]
    for rank,i in enumerate(selected,1):
        subset=np.zeros(len(frame),dtype=bool)
        subset[positions[codes==i]]=True
        item={"group":f"Group {rank}",**association(subset)}
        if include_values:
            item["value"]=str(labels[i])
        groups.append(item)
    signs=[g["spearman"] for g in groups if g["spearman"] is not None]
    p=pooled["spearman"]
    opposite=sum(1 for value in signs if p is not None and abs(p)>=.1 and abs(value)>=.1 and p*value<0)
    return {"left":left,"right":right,"group_column":group,"sample_rows":len(frame),
            "pooled":pooled,"groups":groups,"groups_with_finite_pairs":len(labels),
            "groups_reported":len(groups),"covered_rows":sum(g["paired_rows"] for g in groups),
            "excluded_missing_group_pairs":int((finite&~grouped).sum()),
            "excluded_nonfinite_pairs":int((~finite).sum()),
            "opposite_direction_groups":opposite,
            "interpretation":"Pooled and within-group Spearman coefficients use finite pairs with known group. Opposite-direction screening requires absolute coefficients at least 0.1. Differences may motivate investigation of confounding or composition, but do not establish causality, significance or Simpson's paradox. Unreported groups and missing values can alter conclusions."}
