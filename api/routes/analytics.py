"""FastAPI routes for natural-language querying, SQL validation/execution, schema, and traces."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from api.schemas.query import (
    ExecuteRequest,
    ExecuteResponse,
    QueryRequest,
    QueryResponse,
    ValidateRequest,
    ValidateResponse,
)
from app.service import PlatformService, get_platform_service

router = APIRouter(prefix="/api/v1", tags=["analytics"])


@router.post("/query", response_model=QueryResponse)
def run_natural_language_query(
    payload: QueryRequest,
    service: PlatformService = Depends(get_platform_service),
) -> QueryResponse:
    """Run the autonomous multi-agent workflow for a natural-language question."""
    result = service.run_query(
        question=payload.question,
        session_id=payload.session_id,
        conversation_history=payload.conversation_history,
    )
    return QueryResponse(**result)


@router.post("/query/validate", response_model=ValidateResponse)
def validate_sql(
    payload: ValidateRequest,
    service: PlatformService = Depends(get_platform_service),
) -> ValidateResponse:
    """Validate a SQL query using the SQLGlot AST validator."""
    res = service.validate_sql(payload.sql)
    return ValidateResponse(
        is_valid=res.is_valid,
        sanitized_sql=res.sanitized_sql,
        errors=res.errors,
        warnings=res.warnings,
        referenced_tables=res.referenced_tables,
    )


@router.post("/query/execute", response_model=ExecuteResponse)
def execute_sql(
    payload: ExecuteRequest,
    service: PlatformService = Depends(get_platform_service),
) -> ExecuteResponse:
    """Validate and safely execute a read-only SQL query."""
    res = service.execute_sql(payload.sql)
    return ExecuteResponse(
        success=res.success,
        sql=res.sql,
        columns=res.columns,
        rows=res.rows,
        row_count=res.row_count,
        truncated=res.truncated,
        execution_time_ms=res.execution_time_ms,
        error=res.error,
    )


@router.get("/schema")
def get_schema(
    service: PlatformService = Depends(get_platform_service),
) -> dict[str, Any]:
    """Return discovered database schema metadata."""
    return service.schema.model_dump()


@router.get("/metrics")
def get_metrics(
    service: PlatformService = Depends(get_platform_service),
) -> dict[str, Any]:
    """Return platform execution and latency metrics."""
    return service.get_metrics()


@router.get("/sessions/{session_id}")
def get_session(
    session_id: str,
    service: PlatformService = Depends(get_platform_service),
) -> dict[str, Any]:
    """Return query history for a given session_id."""
    history = service.sessions.get(session_id)
    if history is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"session_id": session_id, "queries": history}


@router.get("/agent-traces/{trace_id}")
def get_agent_trace(
    trace_id: str,
    service: PlatformService = Depends(get_platform_service),
) -> dict[str, Any]:
    """Return detailed agent execution trace for a trace_id."""
    trace = service.traces.get(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="Trace not found.")
    return trace
