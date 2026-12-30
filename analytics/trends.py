"""Deterministic time-series trend, moving average, and percentage-change analysis."""

from typing import Any

import numpy as np
import pandas as pd


def analyze_trends(
    df: pd.DataFrame,
    time_col: str | None = None,
    value_col: str | None = None,
    window: int = 3,
) -> dict[str, Any]:
    """Compute moving averages, period-over-period % changes, and trend direction."""
    if df.empty or len(df) < 2:
        return {"available": False, "reason": "Insufficient rows for trend analysis."}

    if time_col is None:
        for col in df.columns:
            c_lower = str(col).lower()
            if any(k in c_lower for k in ("date", "month", "year", "quarter", "time")):
                time_col = str(col)
                break

    if value_col is None:
        num_cols = list(df.select_dtypes(include=["number"]).columns)
        # Prefer revenue/profit/sales/count over year/quarter index columns
        for col in num_cols:
            if str(col).lower() not in {"year", "quarter", "month"}:
                value_col = str(col)
                break
        if value_col is None and num_cols:
            value_col = str(num_cols[0])

    if time_col is None or value_col is None:
        return {"available": False, "reason": "No time or numeric metric column detected."}

    work = df[[time_col, value_col]].dropna().copy()
    if len(work) < 2:
        return {"available": False, "reason": "Insufficient non-null values."}

    values = work[value_col].astype(float).to_numpy()
    moving_avg = (
        pd.Series(values).rolling(window=min(window, len(values)), min_periods=1).mean()
    )
    pct_changes = pd.Series(values).pct_change().replace([np.inf, -np.inf], np.nan)

    x = np.arange(len(values), dtype=float)
    slope = float(np.polyfit(x, values, 1)[0]) if len(values) >= 2 else 0.0
    direction = "upward" if slope > 1e-6 else ("downward" if slope < -1e-6 else "flat")

    first_val = float(values[0])
    last_val = float(values[-1])
    overall_pct = (
        round(((last_val - first_val) / abs(first_val)) * 100.0, 2)
        if abs(first_val) > 1e-9
        else None
    )

    return {
        "available": True,
        "time_column": time_col,
        "value_column": value_col,
        "periods": len(values),
        "direction": direction,
        "linear_slope": round(slope, 4),
        "overall_pct_change": overall_pct,
        "latest_value": round(last_val, 4),
        "latest_moving_avg": round(float(moving_avg.iloc[-1]), 4),
        "max_pct_increase": (
            round(float(pct_changes.max() * 100.0), 2)
            if pct_changes.notna().any()
            else None
        ),
        "max_pct_decrease": (
            round(float(pct_changes.min() * 100.0), 2)
            if pct_changes.notna().any()
            else None
        ),
    }
