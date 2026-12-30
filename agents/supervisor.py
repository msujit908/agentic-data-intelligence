"""Supervisor agent: intent classification, multi-step planning, and trace initialization."""

import json
import time

from graph.state import AgentState
from llm.prompts.templates import SUPERVISOR_PROMPT
from llm.provider import BaseLLMProvider


class SupervisorAgent:
    """Orchestrates task classification, planning, and conversational context."""

    def __init__(self, llm: BaseLLMProvider) -> None:
        self.llm = llm

    def run(self, state: AgentState) -> AgentState:
        """Classify the user question and initialize execution plan."""
        start = time.perf_counter()
        question = state.get("question", "").strip()
        history = state.get("conversation_history") or []

        # Enrich follow-up questions with prior user context when brief
        effective_question = question
        if history and len(question.split()) <= 8:
            last_user = next(
                (m["content"] for m in reversed(history) if m.get("role") == "user"),
                "",
            )
            if last_user and last_user.lower() != question.lower():
                effective_question = f"{last_user} — follow-up: {question}"

        resp = self.llm.generate(SUPERVISOR_PROMPT.format(question=effective_question))
        intent = "analytical_query"
        plan = [
            "Retrieve relevant schema context",
            "Generate and validate SQL",
            "Execute query and analyze results",
        ]
        is_multi_step = " and " in question.lower() and (
            "compare" in question.lower() or "trend" in question.lower()
        )
        try:
            parsed = json.loads(resp.text)
            intent = str(parsed.get("intent", intent))
            if isinstance(parsed.get("plan"), list) and parsed["plan"]:
                plan = [str(p) for p in parsed["plan"]]
            is_multi_step = bool(parsed.get("is_multi_step", is_multi_step))
        except Exception:
            pass

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "supervisor",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "details": {"intent": intent, "is_multi_step": is_multi_step},
            }
        )
        usage = dict(state.get("token_usage") or {"prompt": 0, "completion": 0, "total": 0})
        usage["prompt"] += resp.prompt_tokens
        usage["completion"] += resp.completion_tokens
        usage["total"] += resp.total_tokens

        return {
            "question": effective_question,
            "intent": intent,
            "plan": plan,
            "is_multi_step": is_multi_step,
            "retry_count": state.get("retry_count", 0),
            "verification_retries": state.get("verification_retries", 0),
            "token_usage": usage,
            "agent_trace": trace,
        }
