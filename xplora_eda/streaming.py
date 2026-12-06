"""Bounded-memory CSV inspection with explicit scope and exact record counts."""
from pathlib import Path
import csv
import math


def inspect_csv(path, *, separator=",", max_columns=1000, max_field_chars=1_000_000,
                missing_tokens=("",)):
    """Scan a CSV without storing rows. Missing tokens are explicit literal strings.

    Numeric convertibility refers to Python float parsing, not a recommended dtype.
    The report does not estimate distributions, duplicates, distinct counts or correlations.
    """
    if not isinstance(separator, str) or len(separator) != 1:
        raise ValueError("separator must be one character")
    for value in (max_columns, max_field_chars):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Budgets must be positive integers")
    if isinstance(missing_tokens, str) or any(not isinstance(x, str) for x in missing_tokens):
        raise TypeError("missing_tokens must be a sequence of strings")
    missing = set(missing_tokens)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=separator, strict=True)
        header = next(reader, [])
        if not header or len(header) > max_columns or any(not c.strip() or len(c) > max_field_chars for c in header):
            raise ValueError("Missing or invalid CSV header")
        if len(header) != len(set(header)):
            raise ValueError("Duplicate CSV column names")
        counts = [{"missing": 0, "finite_numeric_tokens": 0,
                   "nonfinite_numeric_tokens": 0, "other_tokens": 0} for _ in header]
        n = 0
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Malformed CSV record ending on line {reader.line_num}")
            if any(len(v) > max_field_chars for v in row):
                raise ValueError(f"Field length budget exceeded on line {reader.line_num}")
            n += 1
            for value, field in zip(row, counts):
                if value in missing:
                    field["missing"] += 1
                    continue
                try:
                    number = float(value)
                except (ValueError, OverflowError):
                    field["other_tokens"] += 1
                else:
                    field["finite_numeric_tokens" if math.isfinite(number) else "nonfinite_numeric_tokens"] += 1
    return {"rows": n, "columns": len(header), "missing_cells": sum(c["missing"] for c in counts),
            "fields": {name: dict(c, missing_fraction=c["missing"]/n if n else None)
                       for name, c in zip(header, counts)},
            "scope": "CSV token counts only; memory depends on the largest parsed record and number of columns. No full-table EDA."}
