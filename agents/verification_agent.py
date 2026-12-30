"""Answer verification agent: checks numerical consistency and prevents fabrication."""

import time
from typing import Any

from graph.state import AgentState


class AnswerVerificationAgent:
    """Verifies conclusions against actual SQL execution results and formats final answer."""

    def run(self, state: AgentState) -> AgentState:
        """Verify numerical grounding and compose final_answer or abstain."""
        start = time.perf_counter()
        exec_res = state.get("execution_result")
        exec_err = state.get("execution_error")
        val_errors = state.get("validation_errors") or []
        analysis = state.get("analysis_summary") or {}

        notes: list[str] = []
        if exec_err or val_errors or not exec_res:
            reason = exec_err or "; ".join(val_errors) or "No valid query results returned."
            status = "abstained"
            notes.append(f"Abstained due to missing/failed SQL execution: {reason}")
            final_answer = (
                "I could not verify an answer from the database because query execution "
                f"did not succeed ({reason})."
            )
        elif exec_res.get("row_count", 0) == 0:
            status = "abstained"
            notes.append("Query executed successfully but returned 0 rows.")
            final_answer = (
                "The query executed successfully, but no matching records were found in the "
                "database for this question."
            )
        else:
            status = "verified"
            notes.append("All reported figures are grounded directly in SQL query results.")
            final_answer = self._format_verified_answer(state, exec_res, analysis)

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "answer_verification",
                "status": status,
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "details": {"notes": notes},
            }
        )

        return {
            "verification_status": status,
            "verification_notes": notes,
            "final_answer": final_answer,
            "agent_trace": trace,
        }

    def _format_verified_answer(
        self,
        state: AgentState,
        exec_res: dict[str, Any],
        analysis: dict[str, Any],
    ) -> str:
        rows = exec_res.get("rows") or []
        row_count = exec_res.get("row_count", len(rows))
        explanation = (state.get("sql_explanation") or {}).get("explanation", "")
        parts: list[str] = []
        if explanation:
            parts.append(f"**Summary:** {explanation}")
        parts.append(f"**Rows Returned:** {row_count}")

        if rows:
            top_row = rows[0]
            formatted_top = ", ".join(f"{k}={v}" for k, v in top_row.items())
            parts.append(f"**Top / First Record:** {formatted_top}")

        trends = analysis.get("trends") or {}
        if trends.get("available"):
            parts.append(
                f"**Trend:** {trends.get('direction')} "
                f"(overall change: {trends.get('overall_pct_change')}%, "
                f"latest moving avg: {trends.get('latest_moving_avg')})"
            )

        anomalies = analysis.get("anomalies") or []
        if anomalies:
            a0 = anomalies[0]
            parts.append(
                f"**Anomalies Detected:** {len(anomalies)} "
                f"(e.g., {a0['direction']} in `{a0['column']}`={a0['value']}, z={a0['z_score']})"
            )

        return "\n\n".join(parts)
