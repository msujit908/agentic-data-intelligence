"""Automated Plotly chart selection and generation from query results."""

import json
from typing import Any

import pandas as pd
import plotly.express as px


def _fig_to_json_dict(fig: Any) -> dict[str, Any]:
    """Convert a Plotly figure to a pure JSON-serializable dict (no numpy arrays)."""
    return json.loads(fig.to_json())


def build_plotly_chart(
    df: pd.DataFrame,
    question: str = "",
) -> dict[str, Any] | None:
    """Select an appropriate chart type and return a serializable Plotly figure spec."""
    if df.empty or len(df.columns) == 0:
        return None

    num_cols = [str(c) for c in df.select_dtypes(include=["number"]).columns]
    non_num_cols = [str(c) for c in df.select_dtypes(exclude=["number"]).columns]
    q_lower = question.lower()

    # 1. Time-series -> Line chart
    time_col = next(
        (
            str(c)
            for c in df.columns
            if any(k in str(c).lower() for k in ("date", "month", "quarter", "time"))
        ),
        None,
    )
    if time_col and num_cols:
        y_col = next(
            (c for c in num_cols if c.lower() not in {"year", "quarter", "month"}),
            num_cols[0],
        )
        fig = px.line(
            df,
            x=time_col,
            y=y_col,
            markers=True,
            title=f"{y_col} over {time_col}",
        )
        return {"chart_type": "line", "title": fig.layout.title.text, "figure": _fig_to_json_dict(fig)}

    # 2. Relationship between two numeric metrics -> Scatter plot
    if len(num_cols) >= 2 and (
        "relationship" in q_lower or "vs" in q_lower or "price" in q_lower
    ):
        hover_col = non_num_cols[0] if non_num_cols else None
        fig = px.scatter(
            df,
            x=num_cols[0],
            y=num_cols[1],
            hover_name=hover_col,
            title=f"{num_cols[1]} vs {num_cols[0]}",
        )
        return {"chart_type": "scatter", "title": fig.layout.title.text, "figure": _fig_to_json_dict(fig)}

    # 3. Category comparison -> Bar chart
    if non_num_cols and num_cols:
        x_col = non_num_cols[0]
        y_col = num_cols[0]
        fig = px.bar(
            df.head(20),
            x=x_col,
            y=y_col,
            title=f"{y_col} by {x_col}",
        )
        return {"chart_type": "bar", "title": fig.layout.title.text, "figure": _fig_to_json_dict(fig)}

    # 4. Single numeric distribution -> Histogram
    if len(num_cols) == 1:
        fig = px.histogram(df, x=num_cols[0], title=f"Distribution of {num_cols[0]}")
        return {
            "chart_type": "histogram",
            "title": fig.layout.title.text,
            "figure": _fig_to_json_dict(fig),
        }

    return None
