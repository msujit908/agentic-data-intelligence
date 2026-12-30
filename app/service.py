"""Platform service orchestrating database, RAG, LLM, workflow, and telemetry."""

from functools import lru_cache
import time
from typing import Any

from app.config import Settings, get_settings
from database.connection import DatabaseConnector
from database.query_validator import QueryValidator, ValidationResult
from database.safe_executor import ExecutionResult, SafeExecutor
from database.schema_inspector import DatabaseSchema, SchemaInspector
from graph.workflow import AnalyticsWorkflow
from llm.provider import get_llm_provider
from rag.hybrid_search import HybridRetriever
from rag.ingestion import SchemaIngestor


class PlatformService:
    """Singleton-style service managing stateful RAG index, workflow, and session traces."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.connector = DatabaseConnector(settings=settings, read_only=True)
        self.inspector = SchemaInspector(self.connector)
        self.schema: DatabaseSchema = self.inspector.inspect_schema(include_sample_rows=True)
        self.validator = QueryValidator(
            dialect=self.connector.get_sqlglot_dialect(),
            allowed_tables=set(self.schema.get_table_names()),
            table_columns=self.schema.get_table_column_map(),
            max_rows=settings.max_query_rows,
        )
        self.executor = SafeExecutor(
            connector=self.connector,
            validator=self.validator,
            max_rows=settings.max_query_rows,
            timeout_seconds=settings.query_timeout_seconds,
        )
        self.retriever = HybridRetriever()
        docs = SchemaIngestor().ingest_schema(self.schema)
        self.retriever.index_documents(docs)

        self.llm = get_llm_provider(settings)
        self.workflow = AnalyticsWorkflow(
            llm=self.llm,
            retriever=self.retriever,
            validator=self.validator,
            executor=self.executor,
            dialect=self.connector.get_sqlglot_dialect(),
            max_sql_retries=settings.max_sql_retries,
        )

        self.sessions: dict[str, list[dict[str, Any]]] = {}
        self.traces: dict[str, dict[str, Any]] = {}
        self.total_queries: int = 0
        self.successful_executions: int = 0
        self.total_latency_ms: float = 0.0

    def run_query(
        self,
        question: str,
        session_id: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Run the full LangGraph workflow and record session/trace telemetry."""
        start = time.perf_counter()
        state = self.workflow.run(
            question=question,
            session_id=session_id,
            conversation_history=conversation_history,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        sid = str(state["session_id"])
        tid = str(state["trace_id"])
        exec_res = state.get("execution_result")

        self.total_queries += 1
        self.total_latency_ms += latency_ms
        if exec_res is not None and not state.get("execution_error"):
            self.successful_executions += 1

        record = {
            "session_id": sid,
            "trace_id": tid,
            "question": question,
            "sql": state.get("generated_sql", ""),
            "sql_explanation": state.get("sql_explanation", {}),
            "validation_status": state.get("validation_status", "pending"),
            "execution_result": exec_res,
            "analysis_summary": state.get("analysis_summary", {}),
            "chart_spec": state.get("chart_spec"),
            "verification_status": state.get("verification_status", "pending"),
            "final_answer": state.get("final_answer", ""),
            "latency_ms": latency_ms,
            "token_usage": state.get("token_usage", {}),
            "agent_trace": state.get("agent_trace", []),
        }
        self.sessions.setdefault(sid, []).append(record)
        self.traces[tid] = record
        return record

    def validate_sql(self, sql: str) -> ValidationResult:
        """Validate SQL via AST parser."""
        return self.validator.validate(sql)

    def execute_sql(self, sql: str) -> ExecutionResult:
        """Validate and execute SQL safely."""
        return self.executor.execute(sql)

    def get_metrics(self) -> dict[str, Any]:
        """Return aggregate platform metrics."""
        avg_latency = (
            round(self.total_latency_ms / self.total_queries, 2)
            if self.total_queries > 0
            else 0.0
        )
        return {
            "total_queries": self.total_queries,
            "successful_executions": self.successful_executions,
            "success_rate": (
                round(self.successful_executions / self.total_queries, 4)
                if self.total_queries > 0
                else 0.0
            ),
            "avg_latency_ms": avg_latency,
            "active_sessions": len(self.sessions),
        }


@lru_cache
def get_platform_service() -> PlatformService:
    """Return cached PlatformService instance."""
    return PlatformService(get_settings())
