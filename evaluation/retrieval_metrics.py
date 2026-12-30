"""Retrieval evaluation metrics: Recall@K, Precision@K, MRR, and nDCG@K."""

import math
from typing import Any


def compute_retrieval_metrics(
    queries: list[dict[str, Any]],
    k: int = 4,
) -> dict[str, float]:
    """Compute Recall@K, Precision@K, MRR, and nDCG@K over retrieved table lists."""
    n = len(queries)
    if n == 0 or k <= 0:
        return {"recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    recalls: list[float] = []
    precisions: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []

    for item in queries:
        relevant = set(item.get("relevant_tables") or [])
        retrieved = list(item.get("retrieved_tables") or [])[:k]
        if not relevant:
            continue

        # Deduplicate retrieved tables preserving order
        seen: list[str] = []
        for t in retrieved:
            if t not in seen:
                seen.append(t)

        hits = [1 if t in relevant else 0 for t in seen]
        recalls.append(sum(hits) / len(relevant))
        precisions.append(sum(hits) / max(1, len(seen)))

        rr = 0.0
        for rank, h in enumerate(hits, start=1):
            if h == 1:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

        dcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(hits, start=1))
        ideal_hits = [1] * min(len(relevant), k)
        idcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(ideal_hits, start=1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    count = max(1, len(recalls))
    return {
        "recall_at_k": round(sum(recalls) / count, 4),
        "precision_at_k": round(sum(precisions) / count, 4),
        "mrr": round(sum(mrrs) / count, 4),
        "ndcg_at_k": round(sum(ndcgs) / count, 4),
    }
