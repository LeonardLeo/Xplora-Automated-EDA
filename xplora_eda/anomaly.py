"""Aggregate robust multivariate screening; flags are not verified anomalies."""
import numpy as np
import pandas as pd


def robust_distance(frame, columns, *, threshold=3.5):
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Anomaly threshold must be finite and positive")
    usable, skipped, scaled = [], [], []
    for name in columns:
        values = frame[name].to_numpy(dtype=float, na_value=np.nan, copy=True)
        values[~np.isfinite(values)] = np.nan
        finite = values[np.isfinite(values)]
        if len(finite) < 3:
            skipped.append({"column": name, "reason": "insufficient_finite_values"})
            continue
        scale = np.max(np.abs(finite))
        if scale == 0:
            skipped.append({"column": name, "reason": "zero_mad"})
            continue
        normalized = values / scale
        centre = np.nanmedian(normalized)
        mad = np.nanmedian(np.abs(normalized-centre))
        if mad <= 0 or not np.isfinite(mad):
            skipped.append({"column": name, "reason": "zero_mad"})
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            z = (normalized-centre)/(1.4826*mad)
        scaled.append(z)
        usable.append(name)
    report = {"method": "root_mean_square_mad_scaled_distance",
              "columns": usable, "skipped": skipped, "threshold": float(threshold),
              "sample_rows": len(frame), "complete_rows": 0, "flagged_rows": None,
              "warning": "Heuristic on complete sampled rows; ignores covariance and is not a probability or evidence that a row is erroneous."}
    if len(usable) < 2:
        return report
    matrix = np.column_stack(scaled)
    matrix = matrix[np.isfinite(matrix).all(axis=1)]
    report["complete_rows"] = len(matrix)
    if len(matrix):
        # Scale by each row maximum to avoid overflow in squares.
        peak = np.max(np.abs(matrix), axis=1)
        normalized = np.divide(matrix, peak[:, None], out=np.zeros_like(matrix), where=peak[:, None] != 0)
        distances = peak * np.sqrt(np.mean(normalized**2, axis=1))
        report["flagged_rows"] = int((distances > threshold).sum())
    return report
