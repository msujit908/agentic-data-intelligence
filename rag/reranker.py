"""Reranking and compact schema context construction."""

from rag.bm25 import tokenize_identifier_aware
from rag.hybrid_search import RetrievedDocument


class SchemaReranker:
    """Reranks hybrid retrieval results and builds structured LLM schema context."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedDocument],
        top_k: int = 4,
    ) -> list[RetrievedDocument]:
        """Rerank candidate documents using query-term overlap and table priority."""
        if not candidates or top_k <= 0:
            return []

        q_tokens = set(tokenize_identifier_aware(query))
        reranked: list[RetrievedDocument] = []

        for item in candidates:
            doc_tokens = set(tokenize_identifier_aware(item.document.content))
            overlap = (
                len(q_tokens & doc_tokens) / max(1, len(q_tokens))
                if q_tokens
                else 0.0
            )
            type_boost = 0.15 if item.document.doc_type == "table_schema" else 0.0
            new_score = round(0.7 * item.score + 0.3 * overlap + type_boost, 6)
            reranked.append(
                RetrievedDocument(
                    document=item.document,
                    score=new_score,
                    dense_score=item.dense_score,
                    bm25_score=item.bm25_score,
                )
            )

        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[:top_k]

    @staticmethod
    def build_context(docs: list[RetrievedDocument]) -> str:
        """Format reranked schema documents into a concise prompt context block."""
        if not docs:
            return "No relevant schema documents retrieved."
        sections = [
            f"--- [{d.document.doc_type}] {d.document.table_name} (score={d.score:.3f}) ---\n"
            f"{d.document.content}"
            for d in docs
        ]
        return "\n\n".join(sections)
