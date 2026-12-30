"""Typed LangGraph state definition for the multi-agent analytics workflow."""

from typing import Any, Literal, TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""

    session_id: str
    trace_id: str
    question: str
    conversation_history: list[dict[str, str]]

    # Planning & Schema
    intent: str
    plan: list[str]
    is_multi_step: bool
    schema_context: str
    retrieved_docs: list[dict[str, Any]]

    # SQL Lifecycle
    generated_sql: str
    sql_explanation: dict[str, Any]
    validation_status: Literal["pending", "valid", "invalid"]
    validation_errors: list[str]
    requires_human_approval: bool
    human_approved: bool

    # Execution & Retries
    execution_result: dict[str, Any] | None
    execution_error: str | None
    retry_count: int
    max_sql_retries: int

    # Analysis, Visualization & Verification
    analysis_summary: dict[str, Any]
    chart_spec: dict[str, Any] | None
    verification_status: Literal["pending", "verified", "unsupported", "abstained"]
    verification_notes: list[str]
    verification_retries: int

    # Output & Telemetry
    final_answer: str
    token_usage: dict[str, int]
    agent_trace: list[dict[str, Any]]
