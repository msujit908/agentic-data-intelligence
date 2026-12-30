"""SQL execution agent: executes validated read-only SQL via SafeExecutor."""

import time

from database.safe_executor import SafeExecutor
from graph.state import AgentState


class SQLExecutionAgent:
    """Executes validated SQL and captures structured rows or execution errors."""

    def __init__(self, executor: SafeExecutor) -> None:
        self.executor = executor

    def run(self, state: AgentState) -> AgentState:
        """Execute validated SQL and record results or errors in state."""
        start = time.perf_counter()
        sql = state.get("generated_sql", "")
        result = self.executor.execute(sql)

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "sql_execution",
                "status": "completed" if result.success else "error",
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "details": {
                    "row_count": result.row_count,
                    "execution_time_ms": result.execution_time_ms,
                    "error": result.error,
                },
            }
        )

        if result.success:
            return {
                "execution_result": {
                    "sql": result.sql,
                    "columns": result.columns,
                    "rows": result.rows,
                    "row_count": result.row_count,
                    "truncated": result.truncated,
                    "execution_time_ms": result.execution_time_ms,
                },
                "execution_error": None,
                "agent_trace": trace,
            }

        return {
            "execution_result": None,
            "execution_error": result.error or "Query execution failed.",
            "agent_trace": trace,
        }
