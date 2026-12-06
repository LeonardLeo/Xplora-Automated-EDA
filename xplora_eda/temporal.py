"""Time-ordered diagnostics with exact elapsed-time lag matching."""
import numpy as np
import pandas as pd


def temporal_profile(frame, time_column, *, value_columns=(), frequency=None, max_lags=3):
    if time_column not in frame:
        raise ValueError("Time column not found")
    if not pd.api.types.is_datetime64_any_dtype(frame[time_column]):
        raise ValueError("Time column must be explicitly parsed as datetime")
    if not isinstance(max_lags, int) or not 1 <= max_lags <= 24:
        raise ValueError("max_lags must be between 1 and 24")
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
              "lag_associations": [], "warnings": []}
    if repeated:
        result["warnings"].append("Repeated timestamps: lag calculations skipped. Analyse a single series or aggregate explicitly.")
    if step is None:
        result["warnings"].append("Supply a fixed frequency to calculate elapsed-time lags.")
    if repeated or step is None:
        return result
    ordered = frame.loc[dates.notna()].set_index(time_column).sort_index()
    for name in value_columns:
        s = ordered[name].astype(float).replace([np.inf, -np.inf], np.nan)
        for lag in range(1, max_lags + 1):
            # Shift index, not rows: missing periods never become adjacent observations.
            previous = s.copy()
            try:
                previous.index = previous.index + step * lag
            except (OverflowError, ValueError):
                result["warnings"].append("Timestamp arithmetic overflow; one or more lag calculations skipped.")
                continue
            pair = pd.concat([s.rename("current"), previous.rename("previous")], axis=1, join="inner").dropna()
            coefficient = pair.current.corr(pair.previous) if len(pair) >= 3 and pair.current.nunique() > 1 and pair.previous.nunique() > 1 else None
            result["lag_associations"].append({"column": name, "lag": lag, "paired_rows": len(pair),
                "pearson": float(coefficient) if coefficient is not None and np.isfinite(coefficient) else None})
    return result
