"""Visualization agent: selects and builds Plotly chart specifications."""

import time

import pandas as pd

from analytics.charts import build_plotly_chart
from graph.state import AgentState


class VisualizationAgent:
    """Generates Plotly chart specifications from SQL query results."""

    def run(self, state: AgentState) -> AgentState:
        """Build a Plotly chart specification if the result shape is visualizable."""
        start = time.perf_counter()
        exec_res = state.get("execution_result") or {}
        rows = exec_res.get("rows") or []
        question = state.get("question", "")

        chart_spec = None
        if rows:
            df = pd.DataFrame(rows)
            chart_spec = build_plotly_chart(df, question=question)

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "visualization",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "details": {
                    "chart_generated": chart_spec is not None,
                    "chart_type": chart_spec["chart_type"] if chart_spec else None,
                },
            }
        )

        return {
            "chart_spec": chart_spec,
            "agent_trace": trace,
        }
