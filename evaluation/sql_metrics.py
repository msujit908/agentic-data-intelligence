"""SQL generation evaluation metrics (Exact Match, Valid SQL, Execution Accuracy)."""

import re
from typing import Any


def _normalize_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", sql.strip().rstrip(";")).lower()


def _result_signature(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return sorted(tuple(sorted(r.items())) for r in rows)


def compute_sql_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute Exact Match, Valid SQL Rate, Execution Success Rate, and Execution Accuracy."""
    n = len(records)
    if n == 0:
        return {
            "exact_match": 0.0,
            "valid_sql_rate": 0.0,
            "execution_success_rate": 0.0,
            "execution_accuracy": 0.0,
        }

    exact = 0
    valid = 0
    exec_ok = 0
    exec_acc = 0

    for rec in records:
        pred_sql = str(rec.get("pred_sql", ""))
        gold_sql = str(rec.get("gold_sql", ""))
        if gold_sql and _normalize_sql(pred_sql) == _normalize_sql(gold_sql):
            exact += 1
        if rec.get("is_valid"):
            valid += 1
        if rec.get("exec_success"):
            exec_ok += 1
            pred_rows = rec.get("pred_rows")
            gold_rows = rec.get("gold_rows")
            if pred_rows is not None and gold_rows is not None:
                if _result_signature(pred_rows) == _result_signature(gold_rows):
                    exec_acc += 1
            else:
                exec_acc += 1

    return {
        "exact_match": round(exact / n, 4),
        "valid_sql_rate": round(valid / n, 4),
        "execution_success_rate": round(exec_ok / n, 4),
        "execution_accuracy": round(exec_acc / n, 4),
    }
