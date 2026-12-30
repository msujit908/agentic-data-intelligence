"""Pydantic request and response schemas for the FastAPI backend."""

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Natural-language analytics query request."""

    question: str = Field(..., min_length=2, max_length=2000)
    session_id: str | None = None
    conversation_history: list[dict[str, str]] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Structured response from the multi-agent analytics workflow."""

    session_id: str
    trace_id: str
    question: str
    sql: str
    sql_explanation: dict[str, Any] = Field(default_factory=dict)
    validation_status: str
    execution_result: dict[str, Any] | None = None
    analysis_summary: dict[str, Any] = Field(default_factory=dict)
    chart_spec: dict[str, Any] | None = None
    verification_status: str
    final_answer: str
    latency_ms: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)
    agent_trace: list[dict[str, Any]] = Field(default_factory=list)


class ValidateRequest(BaseModel):
    """SQL validation request."""

    sql: str = Field(..., min_length=1)


class ValidateResponse(BaseModel):
    """SQL AST validation response."""

    is_valid: bool
    sanitized_sql: str = ""
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    referenced_tables: list[str] = Field(default_factory=list)


class ExecuteRequest(BaseModel):
    """Validated SQL execution request."""

    sql: str = Field(..., min_length=1)


class ExecuteResponse(BaseModel):
    """Safe SQL execution response."""

    success: bool
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_time_ms: float = 0.0
    error: str | None = None
