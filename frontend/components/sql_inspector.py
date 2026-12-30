"""Reusable Streamlit component for SQL inspection and CSV download."""

from typing import Any

import pandas as pd
import streamlit as st


def render_sql_inspector(result: dict[str, Any]) -> None:
    """Display generated SQL, validation status, execution time, and returned table."""
    with st.expander("SQL Inspection & Results", expanded=True):
        col1, col2 = st.columns([3, 1])
        with col1:
            st.code(result.get("sql", ""), language="sql")
        with col2:
            st.metric("Validation", str(result.get("validation_status", "unknown")).upper())
            exec_res = result.get("execution_result") or {}
            st.metric("Exec Time (ms)", exec_res.get("execution_time_ms", 0.0))
            st.metric("Rows", exec_res.get("row_count", 0))

        explanation = (result.get("sql_explanation") or {}).get("explanation")
        if explanation:
            st.caption(f"Query Explanation: {explanation}")

        rows = exec_res.get("rows") or []
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Results as CSV",
                data=csv_bytes,
                file_name=f"query_results_{result.get('trace_id', 'export')[:8]}.csv",
                mime="text/csv",
            )
