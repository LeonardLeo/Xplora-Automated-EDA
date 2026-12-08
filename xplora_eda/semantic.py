"""Conservative semantic-type suggestions; never cast or replace data."""
import re
import numpy as np
import pandas as pd

ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NUMERIC = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
LEADING_ZERO = re.compile(r"^[+-]?0\d+$")


def suggest_type(series, *, sample_size=1000, random_state=42):
    observed = series.dropna()
    count = len(observed)
    sample = observed.sample(n=sample_size, random_state=random_state) if count > sample_size else observed
    result = {"sampled_nonmissing": len(sample), "total_nonmissing": count,
              "suggestion": "undetermined", "reason": "no observed values"}
    if not count:
        return result

    def suggest(kind, reason, support=1.):
        return dict(result, suggestion=kind, reason=reason, sample_support=float(support))

    if pd.api.types.is_bool_dtype(series):
        return suggest("boolean", "native boolean dtype")
    if pd.api.types.is_datetime64_any_dtype(series):
        return suggest("datetime", "native datetime dtype")
    if pd.api.types.is_timedelta64_dtype(series):
        return suggest("duration", "native duration dtype")
    if pd.api.types.is_complex_dtype(series):
        return suggest("complex", "native complex dtype")
    if pd.api.types.is_numeric_dtype(series):
        if re.search(r"(^|_)(id|code|postcode|zip)(_|$)", str(series.name).lower()):
            return suggest("possible_identifier", "numeric dtype with identifier-like field name")
        return suggest("numeric", "native numeric dtype")
    if not all(isinstance(v, str) for v in sample):
        return suggest("mixed_or_categorical", "non-string object or mixed values; manual review required")
    strings = sample.str.strip()
    if strings.str.fullmatch(LEADING_ZERO).any():
        return suggest("possible_identifier", "leading zeros should be preserved as text")
    if strings.str.lower().isin(["true", "false", "yes", "no"]).all():
        return suggest("boolean_text", "all sampled strings are recognised boolean tokens")
    if strings.str.fullmatch(ISO_DATE).all():
        parsed = pd.to_datetime(strings, format="%Y-%m-%d", errors="coerce")
        support = float(parsed.notna().mean())
        return suggest("iso_date_text" if support == 1 else "date_text_needs_review",
                       "strict YYYY-MM-DD format checked for valid dates", support)
    numeric = strings.str.fullmatch(NUMERIC)
    if numeric.all():
        parsed = pd.to_numeric(strings, errors="coerce").to_numpy(dtype=float)
        if np.isfinite(parsed).all():
            return suggest("numeric_text", "all sampled strings parse as finite numbers")
    if strings.str.len().median() >= 60:
        return suggest("possible_free_text", "median sampled string length at least 60")
    if count >= 20 and observed.nunique() / count >= .95:
        return suggest("possible_identifier_or_text", "high distinct-value fraction")
    return suggest("categorical_text", "no stronger type pattern identified")
