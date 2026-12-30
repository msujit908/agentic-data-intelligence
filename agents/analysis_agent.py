"""Data analysis agent: computes deterministic statistics, trends, and anomalies."""

import time

import pandas as pd

from analytics.anomaly_detection import detect_anomalies
from analytics.statistics import compute_summary_statistics
from analytics.trends import analyze_trends
from graph.state import AgentState


class DataAnalysisAgent:
    """Performs deterministic statistical, trend, and outlier analysis on SQL results."""

    def run(self, state: AgentState) -> AgentState:
        """Analyze execution_result and populate analysis_summary."""
        start = time.perf_counter()
        exec_res = state.get("execution_result") or {}
        rows = exec_res.get("rows") or []

        if not rows:
            summary = {
                "has_data": False,
                "statistics": {"row_count": 0},
                "trends": {"available": False},
                "anomalies": [],
            }
        else:
            df = pd.DataFrame(rows)
            summary = {
                "has_data": True,
                "statistics": compute_summary_statistics(df),
                "trends": analyze_trends(df),
                "anomalies": detect_anomalies(df),
            }

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "data_analysis",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "details": {
                    "has_data": summary["has_data"],
                    "anomaly_count": len(summary["anomalies"]),
                    "trend_available": bool(summary["trends"].get("available")),
                },
            }
        )

        return {
            "analysis_summary": summary,
            "agent_trace": trace,
        }
