"""Bounded robust trend and seasonal-phase diagnostics for fixed grids."""
import numpy as np
import pandas as pd
from scipy.stats import theilslopes


def trend_profile(series, *, step, periods=(), max_points=500, seed=42):
    observed = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    result = {"observed_rows": len(observed), "trend_rows": 0, "slope_per_step": None,
              "seasonal_profiles": [], "warnings": []}
    if len(observed) < 3:
        result["warnings"].append("At least three finite observations are required.")
        return result
    # Use integer nanosecond values without subtracting in int64 arithmetic.
    origin = observed.index[0]
    try:
        delta = observed.index - origin
        aligned = bool(((delta % step) == pd.Timedelta(0)).all())
        x = np.asarray(delta / step, dtype=float)
    except (OverflowError, ValueError):
        result["warnings"].append("Timestamp range exceeds supported arithmetic.")
        return result
    if not np.isfinite(x).all() or np.unique(x).size != len(x):
        result["warnings"].append("Elapsed coordinates cannot be represented distinctly.")
        return result
    y = observed.to_numpy(dtype=float)
    scale = float(np.max(np.abs(y)))
    if scale == 0:
        scale = 1.
    normalized = y/scale
    rng = np.random.default_rng(seed)
    positions = np.sort(rng.choice(len(x), size=max_points, replace=False)) if len(x) > max_points else np.arange(len(x))
    fit = theilslopes(normalized[positions], x[positions])
    slope, intercept = float(fit.slope), float(fit.intercept)
    result["trend_rows"] = len(positions)
    scaled_slope = slope*scale
    result["slope_per_step"] = float(scaled_slope) if np.isfinite(scaled_slope) else None
    if not aligned:
        result["warnings"].append("Seasonal phase analysis requires observations on one fixed grid.")
        return result
    if np.max(x) > 2**53-1:
        result["warnings"].append("Elapsed step counts exceed exact floating-point integer range.")
        return result
    residuals = normalized-(intercept+slope*x)
    if not np.isfinite(residuals).all():
        result["warnings"].append("Nonfinite detrended values; seasonal profiles omitted.")
        return result
    ticks = np.rint(x).astype(np.int64)
    for period in periods:
        profile = {"period": period, "observed_phases": 0, "minimum_phase_count": 0,
                   "phase_variation_fraction": None, "phase_medians": [],
                   "status": "insufficient_coverage"}
        phase = ticks % period
        counts = np.bincount(phase, minlength=period)
        profile["observed_phases"] = int((counts > 0).sum())
        profile["minimum_phase_count"] = int(counts.min())
        # Require at least two observations at every phase.
        if counts.min() >= 2:
            medians = np.array([np.median(residuals[phase == i]) for i in range(period)])
            centre = np.mean(residuals)
            total = float(np.sum((residuals-centre)**2))
            errors = float(np.sum((residuals-medians[phase])**2))
            profile["status"] = "descriptive"
            profile["phase_variation_fraction"] = float(max(0., min(1., 1-errors/total))) if total > 0 else None
            original_units = medians*scale
            profile["phase_medians"] = [float(v) if np.isfinite(v) else None for v in original_units]
        result["seasonal_profiles"].append(profile)
    result["warnings"].append("Theil-Sen slope is estimated on bounded observations. Phase profiles use in-sample detrended residuals; they do not establish predictive seasonality or statistical significance.")
    return result
