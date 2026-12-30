"""Reproducible benchmark & ablation evaluation runner."""

import json
from pathlib import Path
import time

from app.config import Settings
from app.service import PlatformService
from evaluation.agent_metrics import compute_agent_metrics
from evaluation.answer_metrics import compute_answer_metrics
from evaluation.retrieval_metrics import compute_retrieval_metrics
from evaluation.safety_tests import run_safety_suite
from evaluation.sql_metrics import compute_sql_metrics
from scripts.init_sample_db import build_sample_database


BENCHMARK_QUESTIONS = [
    {
        "question": "What were the monthly sales trends over the last two years?",
        "relevant_tables": ["orders", "order_items", "products"],
    },
    {
        "question": "Which products generated the highest revenue?",
        "relevant_tables": ["products", "order_items", "orders"],
    },
    {
        "question": "Compare revenue across different regions.",
        "relevant_tables": ["regions", "customers", "orders", "order_items", "products"],
    },
    {
        "question": "Identify customers whose purchases have decreased.",
        "relevant_tables": ["customers", "orders", "order_items", "products"],
    },
    {
        "question": "What are the top 10 products by profit?",
        "relevant_tables": ["order_items", "products", "orders"],
    },
    {
        "question": "Find unusual changes in monthly sales.",
        "relevant_tables": ["orders", "order_items", "products"],
    },
    {
        "question": "Explain the relationship between product price and sales volume.",
        "relevant_tables": ["products", "order_items", "orders"],
    },
    {
        "question": "Compare quarterly performance across different years.",
        "relevant_tables": ["orders", "order_items", "products"],
    },
]


def run_benchmark(db_path: Path = Path("datasets/sample_sales.db")) -> dict[str, object]:
    """Run full end-to-end evaluation across SQL, Retrieval, Answer, Agent, and Safety."""
    if not db_path.exists():
        build_sample_database(db_path)

    settings = Settings(db_type="sqlite", db_path=str(db_path), llm_provider="mock")
    service = PlatformService(settings)

    sql_records = []
    retrieval_records = []
    workflow_runs = []

    for item in BENCHMARK_QUESTIONS:
        q = str(item["question"])
        start = time.perf_counter()
        res = service.run_query(q)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        exec_res = res.get("execution_result")
        sql_records.append(
            {
                "pred_sql": res.get("sql", ""),
                "is_valid": res.get("validation_status") == "valid",
                "exec_success": exec_res is not None,
            }
        )

        # Extract retrieved tables from trace
        retrieved_tables = []
        for step in res.get("agent_trace", []):
            if step.get("agent") == "schema_retrieval":
                retrieved_tables = step.get("details", {}).get("retrieved_tables", [])

        retrieval_records.append(
            {
                "relevant_tables": item["relevant_tables"],
                "retrieved_tables": retrieved_tables,
            }
        )
        workflow_runs.append({**res, "latency_ms": elapsed_ms})

    report = {
        "sql_metrics": compute_sql_metrics(sql_records),
        "retrieval_metrics": compute_retrieval_metrics(retrieval_records, k=4),
        "answer_metrics": compute_answer_metrics(workflow_runs),
        "agent_metrics": compute_agent_metrics(workflow_runs),
        "safety_metrics": run_safety_suite(service.validator),
    }
    return report


if __name__ == "__main__":
    results = run_benchmark()
    print(json.dumps(results, indent=2))
