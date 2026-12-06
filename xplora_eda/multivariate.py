"""Bounded, aggregate principal component analysis on complete numeric rows."""
import numpy as np


def principal_components(frame, columns, *, components=5):
    if isinstance(components, bool) or not isinstance(components, int) or not 1 <= components <= 30:
        raise ValueError("components must be between 1 and 30")
    result = {"method": "standardised_complete_case_pca", "sample_rows": len(frame),
              "complete_rows": 0, "columns": [], "omitted_constant_columns": [],
              "components": [], "status": "insufficient_data"}
    if len(columns) < 2:
        return result
    matrix = frame[columns].to_numpy(dtype=float, na_value=np.nan, copy=True)
    matrix = matrix[np.isfinite(matrix).all(axis=1)]
    result["complete_rows"] = len(matrix)
    if len(matrix) < 3:
        return result
    scale = np.max(np.abs(matrix), axis=0)
    x = matrix/np.where(scale > 0, scale, 1.)
    x -= x.mean(axis=0)
    spread = x.std(axis=0, ddof=1)
    keep = spread > 0
    result["columns"] = [name for name, flag in zip(columns, keep) if flag]
    result["omitted_constant_columns"] = [name for name, flag in zip(columns, keep) if not flag]
    if keep.sum() < 2:
        return result
    x = x[:, keep]/spread[keep]
    # Symmetric eigendecomposition on a bounded correlation matrix.
    eig, vec = np.linalg.eigh(x.T @ x / (len(x)-1))
    order = np.argsort(eig)[::-1]
    eig = np.maximum(eig[order], 0.)
    vec = vec[:, order]
    total = eig.sum()
    if not total:
        return result
    cumulative = 0.
    for i in range(min(components, len(eig), len(x)-1)):
        direction = vec[:, i].copy()
        # Sign convention only; repeated eigenvalues can rotate across platforms.
        if direction[np.argmax(np.abs(direction))] < 0:
            direction *= -1
        fraction = float(eig[i]/total)
        cumulative += fraction
        result["components"].append({"component": i+1, "eigenvalue": float(eig[i]),
             "explained_variance_fraction": fraction, "cumulative_fraction": min(1., cumulative),
             "weights": {name: float(v) for name, v in zip(result["columns"], direction)}})
    result["status"] = "descriptive"
    result["warning"] = "Sample-based complete-case PCA. Weights are eigenvectors, not causal effects. Components with repeated eigenvalues have nonunique directions. No row scores exported."
    return result
