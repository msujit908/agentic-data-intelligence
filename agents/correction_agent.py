"""SQL correction agent: repairs invalid or failed SQL queries within retry bounds."""

import time

from agents.sql_agent import _extract_json_or_sql
from graph.state import AgentState
from llm.prompts.templates import SQL_CORRECTION_PROMPT
from llm.provider import BaseLLMProvider


class SQLCorrectionAgent:
    """Repairs SQL errors using schema context and increments retry_count."""

    def __init__(self, llm: BaseLLMProvider, dialect: str = "sqlite") -> None:
        self.llm = llm
        self.dialect = dialect

    def run(self, state: AgentState) -> AgentState:
        """Generate a corrected SQL query from validation or execution errors."""
        start = time.perf_counter()
        retry_count = int(state.get("retry_count", 0)) + 1

        errors = list(state.get("validation_errors") or [])
        if state.get("execution_error"):
            errors.append(str(state["execution_error"]))
        error_msg = "; ".join(errors) or "Unknown SQL error"

        prompt = SQL_CORRECTION_PROMPT.format(
            dialect=self.dialect,
            question=state.get("question", ""),
            failed_sql=state.get("generated_sql", ""),
            error_message=error_msg,
            schema_context=state.get("schema_context", ""),
        )
        resp = self.llm.generate(prompt)
        sql, explanation = _extract_json_or_sql(resp.text)

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "sql_correction",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "details": {"retry_count": retry_count, "error_addressed": error_msg[:120]},
            }
        )
        usage = dict(state.get("token_usage") or {"prompt": 0, "completion": 0, "total": 0})
        usage["prompt"] += resp.prompt_tokens
        usage["completion"] += resp.completion_tokens
        usage["total"] += resp.total_tokens

        return {
            "generated_sql": sql,
            "sql_explanation": explanation,
            "retry_count": retry_count,
            "validation_status": "pending",
            "validation_errors": [],
            "execution_error": None,
            "token_usage": usage,
            "agent_trace": trace,
        }
