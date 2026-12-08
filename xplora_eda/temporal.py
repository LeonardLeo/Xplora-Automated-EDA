"""Time-ordered diagnostics with exact elapsed-time lag matching."""
import numpy as np
import pandas as pd
from .trend import trend_profile


def temporal_profile(frame, time_column, *, value_columns=(), frequency=None, max_lags=3, seasonal_lags=(), trend=False, max_trend_points=500):
    if time_column not in frame:
        raise ValueError("Time column not found")
    if not pd.api.types.is_datetime64_any_dtype(frame[time_column]):
        raise ValueError("Time column must be explicitly parsed as datetime")
    if not isinstance(max_lags, int) or not 1 <= max_lags <= 24:
        raise ValueError("max_lags must be between 1 and 24")
    if any(isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 10000 for v in seasonal_lags) or len(seasonal_lags) > 12:
        raise ValueError("Specify at most 12 seasonal lags between 1 and 10000")
    lags = sorted(set(range(1, max_lags + 1)) | set(seasonal_lags))
    if not isinstance(trend, bool) or isinstance(max_trend_points, bool) or not isinstance(max_trend_points, int) or not 3 <= max_trend_points <= 1000:
        raise ValueError("trend must be boolean and max_trend_points between 3 and 1000")
    if trend and frequency is None:
        raise ValueError("trend requires frequency")
    if trend and any(p > 1000 for p in seasonal_lags):
        raise ValueError("Phase profile periods cannot exceed 1000 steps")
    if len(value_columns) > 30 or len(set(value_columns)) != len(value_columns):
        raise ValueError("Specify at most 30 distinct numeric value columns")
    for name in value_columns:
        if name not in frame or not pd.api.types.is_numeric_dtype(frame[name]) or pd.api.types.is_bool_dtype(frame[name]) or pd.api.types.is_complex_dtype(frame[name]):
            raise ValueError(f"Expected numeric value column: {name}")
    step = pd.Timedelta(frequency) if frequency is not None else None
    if step is not None and (pd.isna(step) or step <= pd.Timedelta(0)):
        raise ValueError("frequency must be a positive fixed elapsed duration")
    dates = frame[time_column]
    observed = dates.dropna()
    times = pd.DatetimeIndex(observed.unique()).sort_values()
    gaps = times[1:] - times[:-1]
    repeated = int(observed.duplicated(keep=False).sum())
    result = {"time_column": time_column, "missing_timestamps": int(dates.isna().sum()),
              "duplicate_timestamp_rows": repeated, "out_of_order": not observed.is_monotonic_increasing,
              "distinct_timestamps": len(times), "start": times[0].isoformat() if len(times) else None,
              "end": times[-1].isoformat() if len(times) else None,
              "frequency": str(step) if step is not None else None,
              "intervals_longer_than_frequency": int((gaps > step).sum()) if step is not None else None,
              "intervals_off_grid": int(((gaps % step) != pd.Timedelta(0)).sum()) if step is not None else None,
              "lag_associations": [], "trends": [], "seasonal_lags": list(seasonal_lags), "warnings": []}
    if repeated:
        result["warnings"].append("Repeated timestamps: lag calculations skipped. Analyse a single series or aggregate explicitly.")
    if step is None:
        result["warnings"].append("Supply a fixed frequency to calculate elapsed-time lags.")
    if repeated or step is None:
        return result
    ordered = frame.loc[dates.notna()].set_index(time_column).sort_index()
    for name in value_columns:
        s = ordered[name].astype(float).replace([np.inf, -np.inf], np.nan)
        if trend:
            result['trends'].append(dict(column=name, **trend_profile(s, step=step, periods=seasonal_lags, max_points=max_trend_points)))
        for lag in lags:
            # Shift index, not rows: missing periods never become adjacent observations.
            previous = s.copy()
            try:
                previous.index = previous.index + step * lag
            except (OverflowError, ValueError):
                result["warnings"].append("Timestamp arithmetic overflow; one or more lag calculations skipped.")
                continue
            pair = pd.concat([s.rename("current"), previous.rename("previous")], axis=1, join="inner").dropna()
            coefficient = pair.current.corr(pair.previous) if len(pair) >= 3 and pair.current.nunique() > 1 and pair.previous.nunique() > 1 else None
            result["lag_associations"].append({"column": name, "lag": lag, "seasonal_candidate": lag in seasonal_lags, "paired_rows": len(pair),
                "pearson": float(coefficient) if coefficient is not None and np.isfinite(coefficient) else None})
    return result



def grouped_temporal_profile(frame, time_column, group_column, *, value_columns=(),
                             frequency=None, max_lags=3, seasonal_lags=(),
                             max_groups=20, include_values=False, trend=False, max_trend_points=500):
    """Analyse the largest observed groups separately; do not mix series."""
    if group_column not in frame or group_column == time_column:
        raise ValueError("group_column must be a different existing column")
    if not isinstance(max_groups, int) or isinstance(max_groups, bool) or not 1 <= max_groups <= 100:
        raise ValueError("max_groups must be between 1 and 100")
    if group_column in value_columns:
        raise ValueError("Group identifiers cannot be temporal value columns")
    # Validate even for empty inputs. Use an empty view to avoid duplicate full calculations.
    temporal_profile(frame.iloc[:0], time_column, value_columns=value_columns,
                     frequency=frequency, max_lags=max_lags, seasonal_lags=seasonal_lags, trend=trend, max_trend_points=max_trend_points)
    present = frame[group_column].notna()
    # Factorize preserves first-seen order for tied sizes without sorting mixed labels.
    codes, labels = pd.factorize(frame.loc[present, group_column], sort=False)
    counts = np.bincount(codes, minlength=len(labels))
    order = sorted(range(len(labels)), key=lambda i: (-int(counts[i]), i))[:max_groups]
    positions = np.flatnonzero(present.to_numpy())
    groups = []
    for i in order:
        part = frame.iloc[positions[codes == i]]
        result = temporal_profile(part, time_column, value_columns=value_columns,
                                  frequency=frequency, max_lags=max_lags, seasonal_lags=seasonal_lags, trend=trend, max_trend_points=max_trend_points)
        item = {"group": f"Group {i+1}", "rows": len(part), "diagnostics": result}
        if include_values:
            item["group_value"] = str(labels[i])
        groups.append(item)
    return {"group_column": group_column, "total_groups": len(labels),
            "groups_analysed": len(groups), "missing_group_rows": int((~present).sum()),
            "rows_analysed": sum(g["rows"] for g in groups),
            "groups": groups,
            "warning": "Largest groups only; labels omitted by default. Seasonal-lag correlations suggest periodicity but do not establish seasonality."}
