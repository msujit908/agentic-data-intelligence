"""Schema retrieval agent: hybrid RAG search and reranking for relevant tables."""

import time

from graph.state import AgentState
from rag.hybrid_search import HybridRetriever
from rag.reranker import SchemaReranker


class SchemaRetrievalAgent:
    """Retrieves and reranks relevant database schema context for a question."""

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: SchemaReranker | None = None,
        top_k: int = 8,
        rerank_top_k: int = 4,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker or SchemaReranker()
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k

    def run(self, state: AgentState) -> AgentState:
        """Retrieve relevant schema documents and build compact schema context."""
        start = time.perf_counter()
        question = state.get("question", "")

        candidates = self.retriever.retrieve(question, top_k=self.top_k)
        reranked = self.reranker.rerank(question, candidates, top_k=self.rerank_top_k)
        context = self.reranker.build_context(reranked)

        retrieved_docs = [
            {
                "doc_id": r.document.doc_id,
                "table_name": r.document.table_name,
                "doc_type": r.document.doc_type,
                "score": r.score,
            }
            for r in reranked
        ]

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "schema_retrieval",
                "status": "completed",
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                "details": {
                    "retrieved_tables": [d["table_name"] for d in retrieved_docs],
                    "doc_count": len(retrieved_docs),
                },
            }
        )

        return {
            "schema_context": context,
            "retrieved_docs": retrieved_docs,
            "agent_trace": trace,
        }
