"""Main Streamlit dashboard for Agentic Data Intelligence."""

import os

import httpx
import streamlit as st

from frontend.chat import render_chat_interface


API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Agentic Data Intelligence",
    page_icon="📊",
    layout="wide",
)

st.title("Agentic Data Intelligence – Autonomous Analytics Platform")

tab_chat, tab_dashboard, tab_schema, tab_settings = st.tabs(
    ["Chat Analytics", "Dashboard", "Schema Explorer", "Settings"]
)

with tab_chat:
    render_chat_interface(API_BASE_URL)

with tab_dashboard:
    st.subheader("Platform Metrics")
    try:
        metrics = httpx.get(f"{API_BASE_URL}/api/v1/metrics", timeout=10.0).json()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Queries", metrics.get("total_queries", 0))
        c2.metric("Successful Executions", metrics.get("successful_executions", 0))
        c3.metric("Success Rate", f"{metrics.get('success_rate', 0.0) * 100:.1f}%")
        c4.metric("Avg Latency (ms)", metrics.get("avg_latency_ms", 0.0))
    except Exception as exc:
        st.warning(f"Backend API unavailable at {API_BASE_URL}: {exc}")

with tab_schema:
    st.subheader("Discovered Database Schema")
    try:
        schema = httpx.get(f"{API_BASE_URL}/api/v1/schema", timeout=10.0).json()
        st.caption(f"Database Dialect: `{schema.get('db_type', 'unknown')}`")
        for tbl in schema.get("tables", []):
            with st.expander(f"Table: {tbl['table_name']} (rows: {tbl.get('row_count')})"):
                st.table(tbl.get("columns", []))
    except Exception as exc:
        st.warning(f"Could not fetch schema: {exc}")

with tab_settings:
    st.subheader("Runtime Configuration (Read-Only Non-Secret View)")
    try:
        health = httpx.get(f"{API_BASE_URL}/api/v1/health", timeout=10.0).json()
        st.json(health)
    except Exception as exc:
        st.warning(f"Could not fetch runtime health: {exc}")
