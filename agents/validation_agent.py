"""SQL validation agent: deterministic AST validation via SQLGlot."""

import time

from database.query_validator import QueryValidator
from graph.state import AgentState


class SQLValidationAgent:
    """Validates generated SQL for read-only safety, schema compliance, and row limits."""

    def __init__(self, validator: QueryValidator) -> None:
        self.validator = validator

    def run(self, state: AgentState) -> AgentState:
        """Validate generated_sql and update validation_status and sanitized SQL."""
        start = time.perf_counter()
        raw_sql = state.get("generated_sql", "")
        result = self.validator.validate(raw_sql)

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "sql_validation",
                "status": "valid" if result.is_valid else "invalid",
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "details": {
                    "errors": result.errors,
                    "warnings": result.warnings,
                    "referenced_tables": result.referenced_tables,
                },
            }
        )

        if result.is_valid:
            return {
                "generated_sql": result.sanitized_sql,
                "validation_status": "valid",
                "validation_errors": [],
                "agent_trace": trace,
            }

        return {
            "validation_status": "invalid",
            "validation_errors": result.errors,
            "agent_trace": trace,
        }
