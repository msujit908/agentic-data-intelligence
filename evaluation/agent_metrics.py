"""Agentic workflow reliability, latency, and token consumption metrics."""

from typing import Any


def compute_agent_metrics(runs: list[dict[str, Any]]) -> dict[str, float]:
    """Compute task completion, retry rate, avg steps, latency, and token usage."""
    n = len(runs)
    if n == 0:
        return {
            "task_completion_rate": 0.0,
            "retry_rate": 0.0,
            "avg_agent_steps": 0.0,
            "avg_latency_ms": 0.0,
            "avg_tokens_per_query": 0.0,
        }

    completed = sum(
        1 for r in runs if r.get("execution_result") is not None and r.get("verification_status") == "verified"
    )
    retried = sum(1 for r in runs if int(r.get("retry_count", 0)) > 0)
    total_steps = sum(len(r.get("agent_trace") or []) for r in runs)
    total_latency = sum(float(r.get("latency_ms", 0.0)) for r in runs)
    total_tokens = sum(int((r.get("token_usage") or {}).get("total", 0)) for r in runs)

    return {
        "task_completion_rate": round(completed / n, 4),
        "retry_rate": round(retried / n, 4),
        "avg_agent_steps": round(total_steps / n, 2),
        "avg_latency_ms": round(total_latency / n, 2),
        "avg_tokens_per_query": round(total_tokens / n, 2),
    }
