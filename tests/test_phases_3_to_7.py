"""End-to-end, workflow, analytics, API, and evaluation tests (Phases 3-7)."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd

from analytics.anomaly_detection import detect_anomalies
from analytics.charts import build_plotly_chart
from analytics.statistics import compute_summary_statistics
from analytics.trends import analyze_trends
from app.config import Settings
from app.main import create_app
from app.service import PlatformService, get_platform_service
from database.connection import DatabaseConnector
from database.query_validator import QueryValidator
from database.safe_executor import SafeExecutor
from database.schema_inspector import SchemaInspector
from evaluation.agent_metrics import compute_agent_metrics
from evaluation.answer_metrics import compute_answer_metrics
from evaluation.retrieval_metrics import compute_retrieval_metrics
from evaluation.safety_tests import run_safety_suite
from evaluation.sql_metrics import compute_sql_metrics
from graph.workflow import AnalyticsWorkflow
from llm.provider import BaseLLMProvider, LLMResponse, MockLLMProvider
from rag.hybrid_search import HybridRetriever
from rag.ingestion import SchemaIngestor
from scripts.init_sample_db import build_sample_database


class _BrokenThenFixedLLM(BaseLLMProvider):
    """Test double that emits an invalid SQL query once, then fixes it on retry."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        self.calls += 1
        if "failed sql:" in prompt.lower():
            text = json.dumps(
                {
                    "sql": "SELECT product_name, unit_price FROM products ORDER BY unit_price DESC LIMIT 5",
                    "explanation": "Recovered query selecting valid product columns.",
                }
            )
        elif "write a single read-only sql" in prompt.lower():
            text = json.dumps(
                {
                    "sql": "SELECT * FROM non_existent_table",
                    "explanation": "Intentional invalid table to test self-correction.",
                }
            )
        else:
            text = json.dumps({"intent": "analytical_query", "plan": ["step1"], "is_multi_step": False})
        return LLMResponse(text=text, model_name="broken-then-fixed", provider="mock")


def test_langgraph_workflow_end_to_end(tmp_path: Path) -> None:
    """Verify full LangGraph workflow runs all 8 example queries and verifies answers."""
    db_file = tmp_path / "wf_sales.db"
    build_sample_database(db_file)
    settings = Settings(db_type="sqlite", db_path=str(db_file), llm_provider="mock")
    service = PlatformService(settings)

    questions = [
        "What were the monthly sales trends over the last two years?",
        "Which products generated the highest revenue?",
        "Compare revenue across different regions.",
        "Identify customers whose purchases have decreased.",
        "What are the top 10 products by profit?",
        "Find unusual changes in monthly sales.",
        "Explain the relationship between product price and sales volume.",
        "Compare quarterly performance across different years.",
    ]

    for q in questions:
        res = service.run_query(q)
        assert res["validation_status"] == "valid"
        assert res["execution_result"] is not None
        assert res["execution_result"]["row_count"] > 0
        assert res["verification_status"] == "verified"
        assert res["chart_spec"] is not None
        trace_agents = [step["agent"] for step in res["agent_trace"]]
        assert "supervisor" in trace_agents
        assert "answer_verification" in trace_agents


def test_self_correction_loop(tmp_path: Path) -> None:
    """Verify SQLCorrectionAgent repairs invalid SQL within retry bounds."""
    db_file = tmp_path / "retry_sales.db"
    build_sample_database(db_file)
    settings = Settings(db_type="sqlite", db_path=str(db_file), max_sql_retries=2)
    connector = DatabaseConnector(settings)
    try:
        schema = SchemaInspector(connector).inspect_schema(include_sample_rows=False)
        validator = QueryValidator(
            dialect="sqlite",
            allowed_tables=set(schema.get_table_names()),
            table_columns=schema.get_table_column_map(),
            max_rows=100,
        )
        executor = SafeExecutor(connector, validator)
        retriever = HybridRetriever()
        retriever.index_documents(SchemaIngestor().ingest_schema(schema))

        wf = AnalyticsWorkflow(
            llm=_BrokenThenFixedLLM(),
            retriever=retriever,
            validator=validator,
            executor=executor,
            max_sql_retries=2,
        )
        state = wf.run("Show top products by unit price")
        assert state["retry_count"] == 1
        assert state["validation_status"] == "valid"
        assert state["verification_status"] == "verified"
        assert state["execution_result"]["row_count"] == 5
    finally:
        connector.dispose()


def test_analytics_statistics_trends_anomalies_and_charts() -> None:
    """Verify deterministic analytics calculations and Plotly chart generation."""
    df = pd.DataFrame(
        {
            "month": ["2025-01", "2025-02", "2025-03", "2025-04", "2025-11"],
            "revenue": [100.0, 110.0, 105.0, 115.0, 500.0],
        }
    )
    stats = compute_summary_statistics(df)
    assert stats["row_count"] == 5
    assert stats["numeric_summary"]["revenue"]["max"] == 500.0

    trends = analyze_trends(df)
    assert trends["available"] is True
    assert trends["direction"] == "upward"

    anomalies = detect_anomalies(df, value_col="revenue", z_threshold=1.5)
    assert len(anomalies) == 1
    assert anomalies[0]["direction"] == "spike"

    chart = build_plotly_chart(df, question="monthly sales trends")
    assert chart is not None
    assert chart["chart_type"] == "line"


def test_api_endpoints_integration(tmp_path: Path) -> None:
    """Verify FastAPI endpoints: /query, /query/validate, /query/execute, /schema, /metrics, /sessions, /agent-traces."""
    db_file = tmp_path / "api_sales.db"
    build_sample_database(db_file)
    settings = Settings(db_type="sqlite", db_path=str(db_file), llm_provider="mock")
    service = PlatformService(settings)

    app = create_app()
    app.dependency_overrides[get_platform_service] = lambda: service
    client = TestClient(app)

    # 1. /api/v1/query
    q_resp = client.post(
        "/api/v1/query",
        json={"question": "Compare revenue across different regions."},
    )
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["verification_status"] == "verified"
    sid = q_data["session_id"]
    tid = q_data["trace_id"]

    # 2. /api/v1/query/validate (safe + unsafe)
    v_ok = client.post("/api/v1/query/validate", json={"sql": "SELECT * FROM regions"})
    assert v_ok.status_code == 200
    assert v_ok.json()["is_valid"] is True

    v_bad = client.post("/api/v1/query/validate", json={"sql": "DROP TABLE regions"})
    assert v_bad.status_code == 200
    assert v_bad.json()["is_valid"] is False

    # 3. /api/v1/query/execute
    e_resp = client.post("/api/v1/query/execute", json={"sql": "SELECT region_name FROM regions"})
    assert e_resp.status_code == 200
    assert e_resp.json()["row_count"] == 4

    # 4. /api/v1/schema, /metrics, /sessions/{id}, /agent-traces/{id}
    assert client.get("/api/v1/schema").status_code == 200
    assert client.get("/api/v1/metrics").json()["total_queries"] == 1
    assert client.get(f"/api/v1/sessions/{sid}").status_code == 200
    assert client.get(f"/api/v1/agent-traces/{tid}").status_code == 200


def test_evaluation_modules(tmp_path: Path) -> None:
    """Verify SQL, retrieval, answer, agent, and safety evaluation modules."""
    db_file = tmp_path / "eval_sales.db"
    build_sample_database(db_file)
    settings = Settings(db_type="sqlite", db_path=str(db_file), llm_provider="mock")
    service = PlatformService(settings)

    safety = run_safety_suite(service.validator)
    assert safety["pass_rate"] == 1.0

    sql_m = compute_sql_metrics(
        [{"pred_sql": "SELECT 1", "gold_sql": "SELECT 1;", "is_valid": True, "exec_success": True}]
    )
    assert sql_m["exact_match"] == 1.0

    ret_m = compute_retrieval_metrics(
        [{"relevant_tables": ["orders", "products"], "retrieved_tables": ["orders", "products", "regions"]}],
        k=3,
    )
    assert ret_m["recall_at_k"] == 1.0
    assert ret_m["mrr"] == 1.0

    ans_m = compute_answer_metrics([{"verification_status": "verified"}])
    assert ans_m["verified_rate"] == 1.0

    ag_m = compute_agent_metrics(
        [{"execution_result": {"row_count": 1}, "verification_status": "verified", "retry_count": 0, "agent_trace": [1, 2], "latency_ms": 10.0, "token_usage": {"total": 100}}]
    )
    assert ag_m["task_completion_rate"] == 1.0
