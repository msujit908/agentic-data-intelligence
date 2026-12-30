"""Deterministic Z-score outlier and anomaly detection."""

from typing import Any

import numpy as np
import pandas as pd


def detect_anomalies(
    df: pd.DataFrame,
    value_col: str | None = None,
    z_threshold: float = 2.0,
) -> list[dict[str, Any]]:
    """Identify rows with |z-score| >= z_threshold on the target numeric metric."""
    if df.empty or len(df) < 3:
        return []

    if value_col is None:
        num_cols = list(df.select_dtypes(include=["number"]).columns)
        for col in num_cols:
            if str(col).lower() not in {"year", "quarter", "month", "id"}:
                value_col = str(col)
                break
        if value_col is None and num_cols:
            value_col = str(num_cols[0])

    if value_col is None or value_col not in df.columns:
        return []

    series = pd.to_numeric(df[value_col], errors="coerce")
    mean = float(series.mean())
    std = float(series.std(ddof=0))
    if std <= 1e-9 or np.isnan(std):
        return []

    anomalies: list[dict[str, Any]] = []
    for idx, val in series.items():
        if pd.isna(val):
            continue
        z_score = (float(val) - mean) / std
        if abs(z_score) >= z_threshold:
            row_dict = df.loc[idx].to_dict()
            anomalies.append(
                {
                    "row_index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
                    "column": value_col,
                    "value": round(float(val), 4),
                    "z_score": round(float(z_score), 3),
                    "direction": "spike" if z_score > 0 else "drop",
                    "context": row_dict,
                }
            )
    return anomalies
