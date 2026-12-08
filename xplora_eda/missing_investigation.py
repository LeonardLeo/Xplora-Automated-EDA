"""Bounded missingness investigation with explicit coverage and no causal inference."""
import numpy as np
import pandas as pd
from .diagnostics import _association


def investigate_missingness(frame, *, fields, numeric_columns, candidate_columns,
                             min_pairs=20, max_levels=30, max_fields=10, max_candidates=20):
    """Relate missingness indicators to other missingness and observed values.

    All computations describe the supplied sample. No p-values or mechanism
    classification are inferred from observational associations.
    """
    for value, limit in ((max_fields, 30), (max_candidates, 50)):
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError(f"Investigation limits must be integers in [1, {limit}]")
    if type(min_pairs) is not int or min_pairs < 3:
        raise ValueError("Missingness min_pairs must be at least 3")
    fields = list(fields)
    candidates = list(candidate_columns)
    n = len(frame)
    missing = [c for c in fields if frame[c].isna().any()]
    missing.sort(key=lambda c: -int(frame[c].isna().sum()))
    selected = missing[:max_fields]
    results = []
    for name in selected:
        flag = frame[name].isna()
        count = int(flag.sum())
        finding = {"column": name, "missing_rows": count, "observed_rows": n-count,
                   "missing_fraction": count/n if n else None,
                   "co_missing": [], "observed_associations": [], "skipped": [],
                   "candidate_count": 0}
        for other in [c for c in selected if c != name]:
            mask = frame[other].isna()
            both = int((flag & mask).sum())
            union = int((flag | mask).sum())
            p = float(flag.astype(float).corr(mask.astype(float))) if flag.nunique()>1 and mask.nunique()>1 else None
            finding["co_missing"].append({"column": other, "both_missing": both,
                    "either_missing": union, "jaccard": both/union if union else None,
                    "phi": p if p is not None and np.isfinite(p) else None})
        chosen = [c for c in candidates if c != name][:max_candidates]
        finding["candidate_count"] = len(chosen)
        for other in chosen:
            values = frame[other]
            if other in numeric_columns:
                values = values.astype(float).replace([np.inf,-np.inf],np.nan)
            present = values.notna()
            support = int(present.sum())
            missing_support = int((present & flag).sum())
            observed_support = support-missing_support
            if min(missing_support, observed_support) < min_pairs:
                finding["skipped"].append({"column":other,"reason":"insufficient_support_in_missing_or_observed_group",
                                          "missing_group_rows":missing_support,"observed_group_rows":observed_support})
                continue
            result, reason = _association(flag, values, False, other in numeric_columns,
                                          min_pairs, max_levels)
            if result is None:
                finding["skipped"].append({"column":other,"reason":reason})
            else:
                finding["observed_associations"].append({"column":other,**result,
                        "missing_group_rows":missing_support,"observed_group_rows":observed_support})
        finding["observed_associations"].sort(key=lambda x:-x["coefficient"])
        results.append(finding)
    return {"sample_rows":n,"eligible_missing_fields":len(missing),
            "investigated_fields":len(selected),"candidate_fields":len(candidates),
            "limits":{"max_fields":max_fields,"max_candidates":max_candidates,"min_group_rows":min_pairs},
            "fields":results,
            "interpretation":"Associations can motivate investigation of collection processes. They do not identify MCAR, MAR or MNAR, establish causation, or justify automatic imputation. Comparisons use only observed candidate values; selection and missingness in those values can bias results."}
