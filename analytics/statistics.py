"""Deterministic summary statistics over SQL query result DataFrames."""

from typing import Any

import pandas as pd


def compute_summary_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive statistics for numeric and categorical columns."""
    if df.empty:
        return {"row_count": 0, "numeric_summary": {}, "categorical_summary": {}}

    numeric_summary: dict[str, dict[str, float]] = {}
    for col in df.select_dtypes(include=["number"]).columns:
        series = df[col].dropna()
        if series.empty:
            continue
        numeric_summary[str(col)] = {
            "count": int(series.count()),
            "sum": round(float(series.sum()), 4),
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "std": round(float(series.std(ddof=0)), 4) if len(series) > 1 else 0.0,
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
        }

    categorical_summary: dict[str, list[dict[str, Any]]] = {}
    for col in df.select_dtypes(exclude=["number"]).columns:
        counts = df[col].dropna().astype(str).value_counts().head(5)
        categorical_summary[str(col)] = [
            {"value": idx, "count": int(cnt)} for idx, cnt in counts.items()
        ]

    return {
        "row_count": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
    }
