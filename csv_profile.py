"""Create a compact quality and descriptive-statistics report for a CSV."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def profile(frame, top=5):
    if top < 1:
        raise ValueError("top must be positive")
    if not frame.columns.is_unique:
        raise ValueError("Column names must be unique")
    n = len(frame)
    columns = {}
    for name, values in frame.items():
        missing = int(values.isna().sum())
        report = {"dtype": str(values.dtype), "missing": missing,
                  "missing_fraction": missing / n if n else None,
                  "distinct": int(values.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            finite = values.replace([np.inf, -np.inf], np.nan).dropna()
            report["nonfinite"] = int(values.notna().sum() - len(finite))
            report["numeric"] = {key: float(value) if pd.notna(value) else None
                                 for key, value in finite.describe().items()}
        else:
            report["top_values"] = [{"value": str(v), "count": int(c)}
                                    for v, c in values.value_counts().head(top).items()]
        columns[str(name)] = report
    numeric = frame.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    corr = numeric.corr(min_periods=3)
    correlations = []
    for i, left in enumerate(corr.columns):
        for right in corr.columns[i+1:]:
            value = corr.loc[left, right]
            if pd.notna(value):
                correlations.append({"left": str(left), "right": str(right), "pearson": float(value),
                                     "paired_rows": int(numeric[[left, right]].dropna().shape[0])})
    return {"rows": n, "columns": len(frame.columns), "duplicate_rows": int(frame.duplicated().sum()),
            "missing_cells": int(frame.isna().sum().sum()), "fields": columns,
            "correlations": correlations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--separator", default=",")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = profile(pd.read_csv(args.csv, sep=args.separator))
    result["source_sha256"] = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
