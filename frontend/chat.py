"""Conversational natural-language analytics chat interface."""

import uuid

import httpx
import plotly.graph_objects as go
import streamlit as st

from frontend.components.sql_inspector import render_sql_inspector
from frontend.components.trace_viewer import render_agent_trace


EXAMPLE_QUESTIONS = [
    "What were the monthly sales trends over the last two years?",
    "Which products generated the highest revenue?",
    "Compare revenue across different regions.",
    "Identify customers whose purchases have decreased.",
    "What are the top 10 products by profit?",
    "Find unusual changes in monthly sales.",
    "Explain the relationship between product price and sales volume.",
    "Compare quarterly performance across different years.",
]


def render_chat_interface(api_base_url: str) -> None:
    """Render the conversational analytics tab."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    st.subheader("Ask Your Database in Natural Language")
    selected_example = st.selectbox(
        "Try an example analytical question:",
        [""] + EXAMPLE_QUESTIONS,
    )

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "payload" in msg:
                payload = msg["payload"]
                chart_spec = payload.get("chart_spec")
                if chart_spec and chart_spec.get("figure"):
                    st.plotly_chart(
                        go.Figure(chart_spec["figure"]),
                        use_container_width=True,
                    )
                render_sql_inspector(payload)
                render_agent_trace(payload.get("agent_trace", []))

    prompt = st.chat_input("Ask a question about your data...")
    if not prompt and selected_example and st.button("Run Selected Example"):
        prompt = selected_example

    if prompt:
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_messages
        ]
        st.session_state.chat_messages.append({"role": "user", "content": prompt})

        with st.spinner("Running LangGraph multi-agent workflow..."):
            resp = httpx.post(
                f"{api_base_url}/api/v1/query",
                json={
                    "question": prompt,
                    "session_id": st.session_state.session_id,
                    "conversation_history": history,
                },
                timeout=60.0,
            )
            resp.raise_for_status()
            data = resp.json()

        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": data.get("final_answer", ""),
                "payload": data,
            }
        )
        st.rerun()
