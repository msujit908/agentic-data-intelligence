"""SQL generation agent: converts natural language and schema context into SQL."""

import json
import re
import time

from graph.state import AgentState
from llm.prompts.templates import SQL_GENERATION_PROMPT
from llm.provider import BaseLLMProvider


def _extract_json_or_sql(raw_text: str) -> tuple[str, dict[str, object]]:
    """Parse JSON response from LLM, or extract SQL code block as fallback."""
    cleaned = raw_text.strip()
    try:
        parsed = json.loads(cleaned)
        sql = str(parsed.get("sql", "")).strip()
        meta = {
            "explanation": str(parsed.get("explanation", "")),
            "tables_used": parsed.get("tables_used", []),
            "columns_selected": parsed.get("columns_selected", []),
        }
        return sql, meta
    except Exception:
        pass

    code_match = re.search(r"```(?:sql)?\s*(.*?)```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if code_match:
        return code_match.group(1).strip(), {"explanation": "Generated SQL query."}

    return cleaned, {"explanation": "Generated SQL query."}


class SQLGenerationAgent:
    """Generates read-only SQL queries and structured explanations."""

    def __init__(self, llm: BaseLLMProvider, dialect: str = "sqlite") -> None:
        self.llm = llm
        self.dialect = dialect

    def run(self, state: AgentState) -> AgentState:
        """Generate SQL from question, conversation history, and retrieved schema."""
        start = time.perf_counter()
        history_str = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in (state.get("conversation_history") or [])[-4:]
        ) or "None"

        prompt = SQL_GENERATION_PROMPT.format(
            dialect=self.dialect,
            schema_context=state.get("schema_context", ""),
            conversation_history=history_str,
            question=state.get("question", ""),
        )
        resp = self.llm.generate(prompt)
        sql, explanation = _extract_json_or_sql(resp.text)

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "sql_generation",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "details": {"sql_preview": sql[:120]},
            }
        )
        usage = dict(state.get("token_usage") or {"prompt": 0, "completion": 0, "total": 0})
        usage["prompt"] += resp.prompt_tokens
        usage["completion"] += resp.completion_tokens
        usage["total"] += resp.total_tokens

        return {
            "generated_sql": sql,
            "sql_explanation": explanation,
            "validation_status": "pending",
            "token_usage": usage,
            "agent_trace": trace,
        }
