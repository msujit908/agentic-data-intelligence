"""Conditional edge routing functions for the LangGraph workflow."""

from graph.state import AgentState


def route_after_validation(state: AgentState) -> str:
    """Route to execution if SQL is valid, correction if retries remain, else verification."""
    if state.get("validation_status") == "valid":
        return "sql_execution"

    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_sql_retries", 3))
    if retry_count < max_retries:
        return "sql_correction"
    return "answer_verification"


def route_after_execution(state: AgentState) -> str:
    """Route to data analysis if execution succeeded, correction if retries remain, else verification."""
    if not state.get("execution_error") and state.get("execution_result") is not None:
        return "data_analysis"

    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_sql_retries", 3))
    if retry_count < max_retries:
        return "sql_correction"
    return "answer_verification"
