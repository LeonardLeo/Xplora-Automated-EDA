"""Bounded, descriptive diagnostics. No causal or automatic cleaning claims."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def _finite(series):
    return series.astype(float).replace([np.inf, -np.inf], np.nan)


def missingness(frame, columns, max_patterns=10):
    mask = frame[columns].isna()
    patterns = mask.value_counts(sort=True).head(max_patterns) if len(frame) and columns else []
    return {
        "columns": columns,
        "rows_with_missing": int(mask.any(axis=1).sum()),
        "rows_with_all_missing": int(mask.all(axis=1).sum()) if columns else 0,
        "patterns": [{"missing_columns": [c for c, flag in zip(columns, pattern) if flag],
                      "rows": int(count)} for pattern, count in patterns.items()] if len(patterns) else [],
    }


def _association(left, right, left_numeric, right_numeric, min_pairs, max_levels):
    # Build by position to avoid index alignment surprises on repeated index labels.
    def prepared(series, is_numeric):
        if is_numeric:
            return _finite(series)
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            return series.replace([np.inf, -np.inf], np.nan)
        return series

    a, b = prepared(left, left_numeric), prepared(right, right_numeric)
    pair = pd.DataFrame({"a": a.reset_index(drop=True), "b": b.reset_index(drop=True)}).dropna()
    n = len(pair)
    if n < min_pairs or min(pair.a.nunique(), pair.b.nunique()) < 2:
        return None, "insufficient_variation_or_pairs"
    if left_numeric and right_numeric:
        coefficient = pair.a.corr(pair.b, method="spearman")
        return ({"method": "spearman", "coefficient": float(coefficient), "paired_rows": n}, None) if np.isfinite(coefficient) else (None, "undefined")
    if not left_numeric and not right_numeric:
        if max(pair.a.nunique(), pair.b.nunique()) > max_levels:
            return None, "high_cardinality"
        # Factorise independently to avoid mixed-type ordering problems.
        x, _ = pd.factorize(pair.a, sort=False)
        y, _ = pd.factorize(pair.b, sort=False)
        table = pd.crosstab(x, y)
        chi2, _, _, expected = chi2_contingency(table, correction=False)
        r, k = table.shape
        phi = max(0.0, chi2/n - (k-1)*(r-1)/(n-1))
        denom = min(r - (r-1)**2/(n-1) - 1, k - (k-1)**2/(n-1) - 1)
        if denom <= 0:
            return None, "undefined"
        return {"method": "bias_corrected_cramers_v", "coefficient": float(min(1, np.sqrt(phi/denom))),
                "paired_rows": n, "low_expected_cell_fraction": float((expected < 5).mean())}, None
    category, values = (pair.b, pair.a) if left_numeric else (pair.a, pair.b)
    if category.nunique() > max_levels:
        return None, "high_cardinality"
    codes, _ = pd.factorize(category, sort=False)
    scale = float(np.max(np.abs(values)))
    if not scale or not np.isfinite(scale):
        return None, "undefined"
    values = values.to_numpy(dtype=float) / scale
    centre = values.mean()
    total = np.square(values-centre).sum()
    if not total:
        return None, "undefined"
    between = sum(len(g)*(g.mean()-centre)**2 for g in
                  (values[codes == c] for c in np.unique(codes)))
    return {"method": "eta_squared", "coefficient": float(np.clip(between/total, 0, 1)),
            "paired_rows": n, "groups": int(len(np.unique(codes)))}, None


def target_associations(frame, target, fields, numeric_columns, *, task, min_pairs, max_levels):
    target_numeric = target in numeric_columns and task != "classification"
    results, skipped = [], []
    for name in fields:
        if name == target:
            continue
        result, reason = _association(frame[name], frame[target], name in numeric_columns,
                                      target_numeric, min_pairs, max_levels)
        if result is None:
            skipped.append({"column": name, "reason": reason})
        else:
            results.append({"column": name, **result})
    return {"associations": results, "skipped": skipped,
            "interpretation": "Descriptive associations only. Strong associations may indicate leakage; verify feature availability independently."}
