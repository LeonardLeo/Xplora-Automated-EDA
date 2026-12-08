"""Identifier and target-copy screening with explicit observed-pair coverage."""
import re
import numpy as np
import pandas as pd


def screen_identifiers(frame, columns, *, target=None, min_rows=20):
    if type(min_rows) is not int or min_rows<3:
        raise ValueError("identifier_min_rows must be at least three")
    result=[]
    n=len(frame)
    for name in columns:
        if name==target:
            continue
        s=frame[name]
        observed=s.dropna()
        count=len(observed)
        distinct=int(observed.nunique())
        fraction=distinct/count if count else None
        signals=[]
        if count>=min_rows and fraction>=.98:
            signals.append("near_unique_observed_values")
        if re.search(r"(^|[_ -])(id|identifier|code|key|uuid|postcode|zip)([_ -]|$)",name.lower()):
            signals.append("identifier_like_name")
        if count>=min_rows and all(isinstance(v,str) for v in observed) and observed.str.fullmatch(r"[+-]?0\d+").any():
            signals.append("leading_zero_text")
        row={"column":name,"observed_rows":count,"distinct":distinct,
             "distinct_fraction":fraction,"observed_fraction":count/n if n else None,
             "identifier_signals":signals,"target_copy":None}
        if target is not None:
            t=frame[target]
            mask=s.notna() & t.notna()
            left=s[mask];right=t[mask]
            pairs=len(left)
            if pairs>=min_rows and right.nunique()>=2:
                # Numeric infinities are excluded, not treated as matching values.
                def finite(v):
                    return not isinstance(v,(int,float,np.integer,np.floating)) or bool(np.isfinite(v))
                valid=[(x,y) for x,y in zip(left,right) if finite(x) and finite(y)]
                if len(valid)>=min_rows and len({y for _,y in valid})>=2:
                    def same(x,y):
                        if isinstance(x,(bool,np.bool_)) != isinstance(y,(bool,np.bool_)):
                            return False
                        return bool(x==y)
                    equal=sum(same(x,y) for x,y in valid)
                    row["target_copy"]={"paired_rows":len(valid),"coverage":len(valid)/n,
                                         "equal_fraction":equal/len(valid),"exact_on_observed_pairs":equal==len(valid)}
        result.append(row)
    return {"rows_checked":n,"fields":result,"min_rows":min_rows,
            "interpretation":"Identifiers may be valid business keys, continuous measurements or free text. Exact target copies on observed pairs are investigation candidates, not proof of leakage. Check coverage and feature availability at prediction time; no automatic feature removal."}
