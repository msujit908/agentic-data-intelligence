"""Answer quality and faithfulness evaluation metrics."""

from typing import Any


def compute_answer_metrics(runs: list[dict[str, Any]]) -> dict[str, float]:
    """Compute verified rate, faithfulness rate, and unsupported-answer rate."""
    n = len(runs)
    if n == 0:
        return {
            "verified_rate": 0.0,
            "faithfulness_rate": 0.0,
            "unsupported_answer_rate": 0.0,
        }

    verified = sum(1 for r in runs if r.get("verification_status") == "verified")
    unsupported = sum(1 for r in runs if r.get("verification_status") == "unsupported")
    faithful = sum(
        1
        for r in runs
        if r.get("verification_status") in {"verified", "abstained"}
    )

    return {
        "verified_rate": round(verified / n, 4),
        "faithfulness_rate": round(faithful / n, 4),
        "unsupported_answer_rate": round(unsupported / n, 4),
    }
