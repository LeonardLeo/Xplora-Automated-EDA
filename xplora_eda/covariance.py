"""Regularised covariance-aware screening on a bounded complete-case sample."""
import numpy as np


def covariance_screen(frame, columns, *, threshold=4., ridge=.05):
    if not np.isfinite(threshold) or threshold <= 0 or not np.isfinite(ridge) or not 0 < ridge <= 1:
        raise ValueError("threshold must be positive and ridge must lie in (0, 1]")
    usable, data, skipped = [], [], []
    for name in columns:
        x = frame[name].to_numpy(dtype=float, na_value=np.nan, copy=True)
        x[~np.isfinite(x)] = np.nan
        finite = x[np.isfinite(x)]
        scale = np.max(np.abs(finite)) if len(finite) else 0.
        if not scale or len(finite) < 3:
            skipped.append(name)
            continue
        x /= scale
        median = np.nanmedian(x)
        mad = np.nanmedian(np.abs(x-median))
        if not np.isfinite(mad) or mad <= 0:
            skipped.append(name)
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            x = (x-median)/(1.4826*mad)
        usable.append(name)
        data.append(x)
    result = {"method": "regularised_trimmed_covariance_distance", "columns": usable,
              "skipped_columns": skipped, "sample_rows": len(frame), "complete_rows": 0,
              "reference_rows": 0, "flagged_rows": None, "threshold": float(threshold),
              "ridge": float(ridge), "warning": "Exploratory in-sample heuristic, not a probability, fitted production detector or proof of error."}
    if len(data) < 2:
        return result
    x = np.column_stack(data)
    x = x[np.isfinite(x).all(axis=1)]
    result["complete_rows"] = len(x)
    # Estimate covariance after excluding extreme marginal scores. This is not MCD.
    reference = x[(np.abs(x) <= 4.5).all(axis=1)]
    result["reference_rows"] = len(reference)
    if len(reference) < max(10, 2*len(data)+1):
        return result
    centre = reference.mean(axis=0)
    covariance = np.cov(reference, rowvar=False)
    if not np.isfinite(covariance).all():
        return result
    target = np.trace(covariance)/len(data)
    regularised = (1-ridge)*covariance + ridge*max(float(target), 1e-12)*np.eye(len(data))
    eig, vec = np.linalg.eigh(regularised)
    if np.any(eig <= 0):
        return result
    with np.errstate(over="ignore", invalid="ignore"):
        projected = (x-centre) @ vec / np.sqrt(eig)
        distances = np.linalg.norm(projected, axis=1)
    result["flagged_rows"] = int((distances > threshold).sum())
    result["unscorable_rows"] = int(np.isnan(distances).sum())
    return result
