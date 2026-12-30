"""Safe read-only SQL execution with validation, timeouts, and row limits."""

import time
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import text

from database.connection import DatabaseConnector
from database.query_validator import QueryValidator, ValidationResult


class ExecutionResult(BaseModel):
    """Structured outcome of a validated SQL execution."""

    success: bool
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_time_ms: float = 0.0
    error: str | None = None
    validation: ValidationResult | None = None


class SafeExecutor:
    """Validates and safely executes read-only SQL queries."""

    def __init__(
        self,
        connector: DatabaseConnector,
        validator: QueryValidator,
        max_rows: int = 500,
        timeout_seconds: int = 15,
    ) -> None:
        self.connector = connector
        self.validator = validator
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds

    def execute(self, sql: str) -> ExecutionResult:
        """Validate SQL via AST parser and execute with timeout and row limits."""
        validation = self.validator.validate(sql)
        if not validation.is_valid:
            return ExecutionResult(
                success=False,
                sql=sql,
                error="; ".join(validation.errors),
                validation=validation,
            )

        safe_sql = validation.sanitized_sql
        start = time.perf_counter()

        try:
            with self.connector.connect() as conn:
                if self.connector.db_type == "postgresql":
                    timeout_ms = int(self.timeout_seconds * 1000)
                    conn.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))

                result = conn.execute(text(safe_sql))
                columns = list(result.keys())
                fetched = result.fetchmany(self.max_rows + 1)
                truncated = len(fetched) > self.max_rows
                if truncated:
                    fetched = fetched[: self.max_rows]

                rows = [dict(zip(columns, row)) for row in fetched]
                elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

                return ExecutionResult(
                    success=True,
                    sql=safe_sql,
                    columns=columns,
                    rows=rows,
                    row_count=len(rows),
                    truncated=truncated,
                    execution_time_ms=elapsed_ms,
                    validation=validation,
                )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return ExecutionResult(
                success=False,
                sql=safe_sql,
                execution_time_ms=elapsed_ms,
                error=str(exc),
                validation=validation,
            )
