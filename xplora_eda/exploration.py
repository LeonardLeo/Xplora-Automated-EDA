"""Explicit, bounded mixed-type and subgroup investigations."""
from itertools import combinations
import numpy as np
import pandas as pd
from .diagnostics import _association


def mixed_relationships(frame, columns, numeric_columns, *, min_pairs=3, max_levels=30):
    """Compare selected features without treating unlike effect measures as equivalent."""
    results, skipped = [], []
    for a,b in combinations(columns,2):
        value, reason = _association(frame[a],frame[b],a in numeric_columns,
                                     b in numeric_columns,min_pairs,max_levels)
        if value is None:
            skipped.append({"left":a,"right":b,"reason":reason})
        else:
            results.append({"left":a,"right":b,**value})
    return {"sample_rows":len(frame),"columns":list(columns),"associations":results,
            "skipped":skipped,"interpretation":"Spearman, bias-corrected Cramer's V and eta squared describe different properties. Do not rank unlike measures as a common effect scale."}


def subgroup_profile(frame, group, columns, numeric_columns, *, min_rows=20,max_groups=20,include_values=False):
    """Summarise largest sufficiently supported groups, without exporting small cells."""
    if group not in frame or group in columns:
        raise ValueError("Specify an existing grouping column distinct from measured fields")
    if type(min_rows) is not int or min_rows<2:
        raise ValueError("subgroup_min_rows must be at least two")
    if type(max_groups) is not int or not 1<=max_groups<=50:
        raise ValueError("subgroup_max_groups must be in [1,50]")
    present=frame[group].notna().to_numpy()
    positions=np.flatnonzero(present)
    codes,labels=pd.factorize(frame[group].iloc[positions],sort=False)
    counts=np.bincount(codes,minlength=len(labels))
    selected=sorted((i for i in range(len(labels)) if counts[i]>=min_rows),
                    key=lambda i:(-int(counts[i]),i))[:max_groups]
    groups=[]
    for rank,i in enumerate(selected,1):
        part=frame.iloc[positions[codes==i]]
        entry={"group":f"Group {rank}","rows":len(part),"fields":[]}
        if include_values:
            entry["value"]=str(labels[i])
        for c in columns:
            s=part[c]
            item={"column":c,"missing_fraction":float(s.isna().mean()),
                  "missing_rows":int(s.isna().sum())}
            if c in numeric_columns:
                v=s.to_numpy(dtype=float,na_value=np.nan,copy=True)
                finite=v[np.isfinite(v)]
                item["finite_rows"]=len(finite)
                item["median"]=None
                item["q1"]=None
                item["q3"]=None
                if len(finite)>=min_rows:
                    scale=float(np.max(np.abs(finite))) or 1.
                    q=np.quantile(finite/scale,[.25,.5,.75])*scale
                    item.update(q1=float(q[0]),median=float(q[1]),q3=float(q[2]))
            entry["fields"].append(item)
        groups.append(entry)
    return {"group_column":group,"sample_rows":len(frame),"groups_total":len(labels),
            "groups_reported":len(groups),"covered_rows":sum(g["rows"] for g in groups),
            "missing_group_rows":int((~present).sum()),
            "suppressed_small_groups":int((counts<min_rows).sum()),
            "min_rows":min_rows,"max_groups":max_groups,"groups":groups,
            "interpretation":"Descriptive group profiles, not causal or fairness findings. Small groups and numerical summaries with insufficient support are omitted. Aggregates and missing counts can still reveal sensitive information; this is not a privacy guarantee."}
