"""Reusable Streamlit component for visualizing LangGraph agent execution traces."""

from typing import Any

import streamlit as st


def render_agent_trace(agent_trace: list[dict[str, Any]]) -> None:
    """Display step-by-step agent execution stages, status, and durations."""
    with st.expander("Agent Execution Trace", expanded=False):
        if not agent_trace:
            st.info("No agent trace recorded.")
            return
        for idx, step in enumerate(agent_trace, start=1):
            agent_name = step.get("agent", "unknown")
            status = step.get("status", "unknown")
            duration = step.get("duration_ms", 0.0)
            st.markdown(
                f"**{idx}. `{agent_name}`** — status: `{status}` | `{duration} ms`"
            )
            details = step.get("details")
            if details:
                st.json(details)
