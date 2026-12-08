"""Local exploratory data analysis for tabular data."""
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math

import numpy as np
import pandas as pd
from .diagnostics import missingness, target_associations
from .report import render_html
from .temporal import temporal_profile, grouped_temporal_profile
from .anomaly import robust_distance
from .semantic import suggest_type
from .covariance import covariance_screen
from .multivariate import principal_components
from .missing_investigation import investigate_missingness
from .exploration import mixed_relationships, subgroup_profile
from .distribution_shape import shape_report, missing_uncertainty
from .identifiers import screen_identifiers
from .stratified import stratified_relationship
from .investigation_findings import investigation_findings


def _number(value):
    """Return a finite JSON number or None."""
    return float(value) if pd.notna(value) and math.isfinite(float(value)) else None


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _load(data, separator, max_input_rows, max_input_cells):
    if isinstance(data, pd.DataFrame):
        if len(data) > max_input_rows or data.size > max_input_cells:
            raise ValueError('Input exceeds configured row/cell budget')
        return data
    path = Path(data)
    if path.suffix.lower() != ".csv":
        raise ValueError("Supply a DataFrame or an uncompressed CSV file")
    if not isinstance(separator, str) or len(separator) != 1:
        raise ValueError("separator must be one character")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=separator, strict=True)
        header = next(reader, [])
        if not header or any(not name.strip() for name in header):
            raise ValueError("CSV requires a non-empty header for every column")
        if len(header) != len(set(header)):
            raise ValueError("Duplicate CSV column names")
        count = 0
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Malformed CSV record ending on line {reader.line_num}")
            count += 1
            if count > max_input_rows or count * len(header) > max_input_cells:
                raise ValueError("Input exceeds configured row/cell budget")
    return pd.read_csv(path, sep=separator, encoding="utf-8-sig")


def _numeric(values):
    finite = values.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    stats = {
        "finite_count": len(finite),
        "nonfinite_count": int(values.notna().sum() - len(finite)),
        "mean": _number(finite.mean()), "median": _number(finite.median()),
        "std": _number(finite.std()), "min": _number(finite.min()),
        "max": _number(finite.max()), "skew": _number(finite.skew()) if len(finite) >= 3 else None,
        "zeros": int((finite == 0).sum()), "negative": int((finite < 0).sum()),
    }
    q1, q3 = (_number(finite.quantile(q)) for q in (.25, .75))
    stats.update(q1=q1, q3=q3, iqr_outliers=None)
    if q1 is not None and q3 is not None and q3 > q1:
        iqr = q3 - q1
        stats["iqr_outliers"] = int(((finite < q1 - 1.5 * iqr) |
                                     (finite > q3 + 1.5 * iqr)).sum())
    return stats


def _histogram(values, bins=12):
    finite = values.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if not len(finite):
        return {"edges": [], "counts": []}
    low, high = float(finite.min()), float(finite.max())
    if low == high:
        return {"edges": [low, high], "counts": [len(finite)]}
    scale = max(abs(low), abs(high))
    counts, edges = np.histogram(finite/scale, bins=bins)
    return {"edges": (edges*scale).tolist(), "counts": counts.tolist()}


_RECOMMENDATIONS = {
    "all_missing": "Confirm whether this field is expected and whether its source is available.",
    "constant_nonmissing": "Check whether the field should vary; a constant may have limited predictive information.",
    "high_missingness": "Investigate the missingness mechanism and collection process before choosing a treatment.",
    "nonfinite_values": "Review division, overflow and source-system error codes; do not treat infinity as zero.",
    "iqr_outliers": "Inspect flagged values and domain limits. Unusual observations may be valid.",
    "high_cardinality_possible_identifier": "Check whether this field identifies individuals or records before using it as a feature.",
    "not_profiled_numerically": "Review the field type and choose a domain-appropriate representation.",
}


def _kind(series):
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_timedelta64_dtype(series):
        return "duration"
    if pd.api.types.is_complex_dtype(series):
        return "unsupported_numeric"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "categorical"


def _pairs(frame, fields, method, min_pairs):
    if len(fields) < 2:
        return []
    numeric = frame[fields].astype(float).replace([np.inf, -np.inf], np.nan)
    matrix = numeric.corr(method=method, min_periods=min_pairs)
    observed = numeric.notna().astype("int64")
    counts = observed.T @ observed
    return [
        {"left": left, "right": right, "coefficient": _number(matrix.loc[left, right]),
         "paired_rows": int(counts.loc[left, right])}
        for i, left in enumerate(fields) for right in fields[i + 1:]
        if pd.notna(matrix.loc[left, right])
    ]


def _target_report(frame, target, fields, min_pairs):
    series = frame[target]
    result = {"name": target, "kind": _kind(series),
              "missing": int(series.isna().sum()), "distinct": int(series.nunique(dropna=True))}
    if result["kind"] == "numeric":
        associations = []
        target_values = series.astype(float).replace([np.inf, -np.inf], np.nan)
        for name in fields:
            if name == target:
                continue
            pair = pd.concat([frame[name].astype(float).replace([np.inf, -np.inf], np.nan),
                              target_values], axis=1).dropna()
            if len(pair) >= min_pairs and pair.iloc[:, 0].nunique() > 1 and pair.iloc[:, 1].nunique() > 1:
                associations.append({"column": name, "pearson": _number(pair.iloc[:, 0].corr(pair.iloc[:, 1])),
                                     "paired_rows": len(pair)})
        result["numeric_associations"] = associations
    else:
        counts = series.value_counts(dropna=True)
        result["largest_class_fraction"] = _ratio(int(counts.iloc[0]), int(counts.sum())) if len(counts) else None
        result["smallest_class_count"] = int(counts.iloc[-1]) if len(counts) else None
    return result


@dataclass
class Report:
    """A serialisable report. Export only to locations you are authorised to use."""
    summary: dict

    def to_dict(self):
        return json.loads(json.dumps(self.summary, allow_nan=False))

    def to_json(self, path=None):
        output = json.dumps(self.summary, indent=2, allow_nan=False, ensure_ascii=False)
        if path is not None:
            Path(path).write_text(output + "\n", encoding="utf-8")
        return output

    def to_interactive_html(self, path=None):
        """Export an offline, paginated analytical workspace."""
        from .interactive import eda_workspace
        content = eda_workspace(self.summary, render_html(self.summary))
        if path is not None:
            Path(path).write_text(content, encoding="utf-8")
        return content

    def to_html(self, path=None):
        content = render_html(self.summary)
        if path is not None:
            Path(path).write_text(content, encoding="utf-8")
        return content


def analyse(data, *, target=None, separator=",", top=5, include_values=False,
            max_correlation_columns=30, min_pairs=3, methods=("pearson", "spearman"), task=None,
            max_relationship_rows=50_000, max_category_levels=30, random_state=42,
            max_input_rows=2_000_000, max_input_cells=20_000_000,
            time_column=None, frequency=None, max_lags=3, anomaly_threshold=None,
            semantic_sample_size=1000, covariance_threshold=None,
            group_column=None, max_time_groups=20, seasonal_lags=(),
            trend=False, max_trend_points=500, pca_components=None, missing_investigation=False,
            missing_min_group_rows=20, missing_max_fields=10, missing_max_candidates=20,
            mixed_columns=(), subgroup_column=None, subgroup_fields=(),
            subgroup_min_rows=20, subgroup_max_groups=20,
            shape_columns=(), shape_max_points=2000, uncertainty_columns=(), uncertainty_confidence=.95, identifier_columns=(), identifier_min_rows=20, stratified_pairs=(), stratified_group=None,
            stratified_min_pairs=20, stratified_max_groups=20):
    """Profile a DataFrame or CSV without changing it.

    Value labels are omitted by default. Aggregate statistics can still disclose
    sensitive information; export only where authorised.
    """
    if isinstance(top, bool) or not isinstance(top, int) or top < 1:
        raise ValueError("top must be a positive integer")
    if not isinstance(max_correlation_columns, int) or not 2 <= max_correlation_columns <= 200:
        raise ValueError("max_correlation_columns must be between 2 and 200")
    if not isinstance(min_pairs, int) or min_pairs < 3:
        raise ValueError("min_pairs must be at least 3")
    if not methods or len(set(methods)) != len(methods) or set(methods) - {"pearson", "spearman"}:
        raise ValueError("methods must contain pearson and/or spearman without duplicates")
    if task not in (None, "exploration", "classification", "regression", "forecasting"):
        raise ValueError("Unsupported task")
    if isinstance(max_relationship_rows, bool) or not isinstance(max_relationship_rows, int) or max_relationship_rows < min_pairs:
        raise ValueError("max_relationship_rows must be an integer at least min_pairs")
    if not isinstance(max_category_levels, int) or not 2 <= max_category_levels <= 100:
        raise ValueError("max_category_levels must be between 2 and 100")
    for limit in (max_input_rows, max_input_cells):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Input budgets must be positive integers")
    if isinstance(semantic_sample_size, bool) or not isinstance(semantic_sample_size, int) or not 1 <= semantic_sample_size <= 10_000:
        raise ValueError('semantic_sample_size must be between 1 and 10000')
    frame = _load(data, separator, max_input_rows, max_input_cells)
    if not frame.columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in frame.columns):
        raise ValueError("Column names must be unique, non-empty strings")
    if target is not None and target not in frame:
        raise ValueError("Target column not found")
    if target is not None and _kind(frame[target]) not in ("numeric", "categorical", "boolean"):
        raise ValueError("Target must be numeric, categorical or boolean")
    if task == "regression" and target is not None and _kind(frame[target]) != "numeric":
        raise ValueError("Regression requires a numeric target")
    n = len(frame)
    fields, numeric, warnings = {}, [], []
    for name, series in frame.items():
        try:
            distinct = int(series.nunique(dropna=True))
        except TypeError as exc:
            raise ValueError(f"Column {name!r} contains unsupported nested values") from exc
        missing = int(series.isna().sum())
        kind = _kind(series)
        info = {"dtype": str(series.dtype), "kind": kind, "missing": missing,
                "missing_fraction": _ratio(missing, n), "distinct": distinct, "flags": []}
        if n and missing == n:
            info["flags"].append("all_missing")
        elif distinct == 1:
            info["flags"].append("constant_nonmissing")
        if n and missing / n >= .5:
            info["flags"].append("high_missingness")
        if kind == "numeric":
            stats = _numeric(series)
            info["numeric"] = stats
            info["histogram"] = _histogram(series)
            if stats["nonfinite_count"]:
                info["flags"].append("nonfinite_values")
            if stats["iqr_outliers"]:
                info["flags"].append("iqr_outliers")
            if stats["finite_count"] >= min_pairs and series.replace([np.inf, -np.inf], np.nan).nunique() > 1:
                numeric.append(name)
        elif kind == "datetime":
            info["date_range"] = {"min": series.min().isoformat() if missing < n else None,
                                  "max": series.max().isoformat() if missing < n else None}
        elif kind == "categorical" or kind == "boolean":
            counts = series.value_counts(dropna=True)
            info["top_counts"] = [int(c) for c in counts.head(top)]
            if include_values:
                info["top_values"] = [{"value": str(v), "count": int(c)} for v, c in counts.head(top).items()]
            if distinct >= 20 and _ratio(distinct, n - missing) >= .9:
                info["flags"].append("high_cardinality_possible_identifier")
        else:
            info["flags"].append("not_profiled_numerically")
        info["semantic"] = suggest_type(series, sample_size=semantic_sample_size, random_state=random_state)
        fields[name] = info
    if n == 0:
        warnings.append("Dataset contains no rows.")
    if len(frame.columns) == 0:
        warnings.append("Dataset contains no columns.")
    duplicate_rows = int(frame.duplicated().sum()) if len(frame.columns) else 0
    if duplicate_rows:
        warnings.append("Repeated rows are counted, not removed.")
    selected = numeric[:max_correlation_columns]
    if len(numeric) > len(selected):
        warnings.append("Numeric relationships are limited to the first eligible columns in input order.")
    sampled = frame.sample(n=max_relationship_rows, random_state=random_state) if n > max_relationship_rows else frame
    if len(sampled) < n:
        warnings.append("Relationship diagnostics use a deterministic row sample; column summaries use all rows.")
    relationships = [dict(p, method=method) for method in methods
                     for p in _pairs(sampled, selected, method, min_pairs)]
    eligible = [c for c in frame if fields[c]["kind"] in ("numeric", "categorical", "boolean")]
    limited = eligible[:max_correlation_columns]
    if target is not None and target not in limited:
        limited = limited[:max_correlation_columns-1] + [target]
    target_info = None
    if target is not None:
        target_info = _target_report(sampled, target, selected, min_pairs)
        if task == "classification" or _kind(frame[target]) in ("categorical", "boolean"):
            target_series = frame[target]
            if _kind(target_series) == "numeric":
                target_series = target_series.replace([np.inf, -np.inf], np.nan)
            counts = target_series.value_counts(dropna=True)
            target_info["largest_class_fraction"] = _ratio(int(counts.iloc[0]), int(counts.sum())) if len(counts) else None
            target_info["smallest_class_count"] = int(counts.iloc[-1]) if len(counts) else None
            if task == "classification":
                target_info.pop("numeric_associations", None)
        target_info.update(target_associations(sampled, target, limited, [c for c in frame if fields[c]["kind"] == "numeric"], task=task, min_pairs=min_pairs, max_levels=max_category_levels))
        target_info["relationship_rows"] = len(sampled)
        target_info["missing"] = int(frame[target].isna().sum())
        target_info["distinct"] = int(frame[target].nunique(dropna=True))
        if len(eligible) > len(limited):
            warnings.append("Target diagnostics are limited to the configured number of eligible columns.")
    missing_fields = [c for c in frame if fields[c]["missing"]][:max_correlation_columns]
    patterns = missingness(sampled, missing_fields)
    patterns["sample_rows"] = len(sampled)
    patterns["scope"] = "selected columns only"
    if sum(bool(fields[c]["missing"]) for c in frame) > len(missing_fields):
        warnings.append("Missingness patterns are restricted to the first columns with missing values.")
    if any(f["flags"] for f in fields.values()):
        warnings.append("Column flags are screening observations, not automatic cleaning instructions.")
    if time_column is None and (frequency is not None or group_column is not None or seasonal_lags or trend):
        raise ValueError("frequency, group_column and seasonal_lags require time_column")
    if seasonal_lags and frequency is None:
        raise ValueError("seasonal_lags require frequency")
    time_values = [c for c in selected if c != group_column][:30]
    if group_column is not None:
        temporal = grouped_temporal_profile(frame, time_column, group_column, value_columns=time_values,
                                            frequency=frequency, max_lags=max_lags, seasonal_lags=seasonal_lags,
                                            max_groups=max_time_groups, include_values=include_values,
                                            trend=trend, max_trend_points=max_trend_points)
    elif time_column is not None:
        temporal = temporal_profile(frame, time_column, value_columns=time_values,
                                    frequency=frequency, max_lags=max_lags, seasonal_lags=seasonal_lags,
                                    trend=trend, max_trend_points=max_trend_points)
    else:
        temporal = None
    anomalies = robust_distance(sampled, [c for c in selected if c != target],
                                threshold=anomaly_threshold) if anomaly_threshold is not None else None
    covariance = covariance_screen(sampled, [c for c in selected if c != target][:30], threshold=covariance_threshold) if covariance_threshold is not None else None
    pca = principal_components(sampled, [c for c in selected if c != target and c != group_column][:30], components=pca_components) if pca_components is not None else None
    if type(missing_investigation) is not bool:
        raise ValueError("missing_investigation must be boolean")
    investigation = investigate_missingness(sampled, fields=list(frame),
        numeric_columns=[c for c in frame if fields[c]["kind"] == "numeric"],
        candidate_columns=eligible, min_pairs=missing_min_group_rows,
        max_levels=max_category_levels, max_fields=missing_max_fields,
        max_candidates=missing_max_candidates) if missing_investigation else None
    def select_fields(names):
        if isinstance(names,str):
            raise TypeError("Specify a sequence of field names")
        names=tuple(names)
        if len(names)>30 or len(set(names))!=len(names) or any(c not in eligible for c in names):
            raise ValueError("Select at most 30 distinct numeric or categorical fields")
        return names
    mixed_columns=select_fields(mixed_columns)
    subgroup_fields=select_fields(subgroup_fields)
    if mixed_columns and len(mixed_columns)<2:
        raise ValueError("Mixed exploration requires at least two fields")
    if bool(subgroup_fields)!=(subgroup_column is not None):
        raise ValueError("Specify both subgroup_column and subgroup_fields")
    numeric_fields=[c for c in frame if fields[c]["kind"]=="numeric"]
    mixed=mixed_relationships(sampled,mixed_columns,numeric_fields,min_pairs=min_pairs,max_levels=max_category_levels) if mixed_columns else None
    subgroups=subgroup_profile(sampled,subgroup_column,subgroup_fields,numeric_fields,min_rows=subgroup_min_rows,max_groups=subgroup_max_groups,include_values=include_values) if subgroup_fields else None
    def diagnostic_fields(names,limit):
        if isinstance(names,str):
            raise TypeError("Specify a sequence of field names")
        names=tuple(names)
        if len(names)>limit or len(set(names))!=len(names) or any(c not in frame for c in names):
            raise ValueError(f"Select at most {limit} distinct existing fields")
        return names
    shape_columns=diagnostic_fields(shape_columns,10)
    uncertainty_columns=diagnostic_fields(uncertainty_columns,30)
    if any(c not in numeric_fields for c in shape_columns):
        raise ValueError("Distribution shape requires numeric fields")
    shapes=shape_report(sampled,shape_columns,max_points=shape_max_points,seed=random_state) if shape_columns else None
    uncertainty=missing_uncertainty(frame,uncertainty_columns,confidence=uncertainty_confidence) if uncertainty_columns else None
    identifier_columns=diagnostic_fields(identifier_columns,30)
    if any(c not in eligible for c in identifier_columns):
        raise ValueError("Identifier screening requires eligible numeric or categorical fields")
    identifiers=screen_identifiers(frame,identifier_columns,target=target,min_rows=identifier_min_rows) if identifier_columns else None
    if isinstance(stratified_pairs,str):
        raise TypeError("Supply a sequence of numeric field pairs")
    stratified_pairs=tuple(stratified_pairs)
    if len(stratified_pairs)>10 or bool(stratified_pairs)!=(stratified_group is not None):
        raise ValueError("Specify up to 10 pairs and a grouping field together")
    pairs=[]
    for pair in stratified_pairs:
        if not isinstance(pair,(tuple,list)) or len(pair)!=2 or any(c not in numeric_fields for c in pair):
            raise ValueError("Stratified pairs must select two numeric fields")
        pairs.append(list(pair))
    if stratified_group is not None and stratified_group not in eligible:
        raise ValueError("Select an eligible grouping field")
    stratified=[stratified_relationship(sampled,a,b,stratified_group,min_pairs=stratified_min_pairs,
                 max_groups=stratified_max_groups,include_values=include_values) for a,b in pairs]
    suggestions=investigation_findings(missingness=investigation,identifiers=identifiers,shapes=shapes,stratified=stratified)
    return Report({
        "investigation_findings":suggestions,"stratified_relationships":stratified,"identifier_screening":identifiers,"distribution_shape":shapes,"missing_uncertainty":uncertainty,"mixed_relationships":mixed,"subgroups":subgroups,"missing_investigation": investigation, "pca": pca, "covariance_screening": covariance, "temporal": temporal, "multivariate_screening": anomalies,
        "rows": n, "columns": len(frame.columns), "duplicate_rows": duplicate_rows,
        "missing_cells": int(frame.isna().sum().sum()), "fields": fields,
        "correlation_columns": selected, "correlations": relationships,
        "target": target_info, "missingness": patterns,
        "findings": [{"column": name, "code": flag, "recommendation": _RECOMMENDATIONS[flag]}
                     for name, info in fields.items() for flag in info["flags"]],
        "relationship_rows": len(sampled), "task": task,
        "warnings": warnings,
        "settings": {"top": top, "include_values": include_values, "min_pairs": min_pairs,
                     "methods": list(methods), "max_correlation_columns": max_correlation_columns,
                     "max_relationship_rows": max_relationship_rows, "max_category_levels": max_category_levels,
                     "random_state": random_state, "max_input_rows": max_input_rows,
                     "max_input_cells": max_input_cells,
                     "time_column": time_column, "frequency": str(frequency) if frequency is not None else None,
                     "max_lags": max_lags, "anomaly_threshold": anomaly_threshold,
                     "semantic_sample_size": semantic_sample_size, "covariance_threshold": covariance_threshold,
                     "group_column": group_column, "max_time_groups": max_time_groups,
                     "seasonal_lags": list(seasonal_lags), "trend": trend, "max_trend_points": max_trend_points, "pca_components": pca_components, "missing_investigation": missing_investigation,
                     "missing_min_group_rows": missing_min_group_rows, "missing_max_fields": missing_max_fields,
                     "missing_max_candidates": missing_max_candidates, "mixed_columns":list(mixed_columns),
                     "subgroup_column":subgroup_column,"subgroup_fields":list(subgroup_fields),
                     "subgroup_min_rows":subgroup_min_rows,"subgroup_max_groups":subgroup_max_groups,
                     "shape_columns":list(shape_columns),"shape_max_points":shape_max_points,
                     "uncertainty_columns":list(uncertainty_columns),"uncertainty_confidence":uncertainty_confidence,"identifier_columns":list(identifier_columns),
                     "identifier_min_rows":identifier_min_rows,"stratified_pairs":pairs,"stratified_group":stratified_group,
                     "stratified_min_pairs":stratified_min_pairs,"stratified_max_groups":stratified_max_groups},
    })
