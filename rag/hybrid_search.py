"""Hybrid dense (FAISS) + sparse (BM25) retrieval for database schemas."""

from pydantic import BaseModel

from rag.bm25 import BM25Retriever
from rag.chunking import DocumentChunker
from rag.embeddings import EmbeddingProvider
from rag.ingestion import SchemaDocument
from rag.vector_store import FAISSVectorStore


class RetrievedDocument(BaseModel):
    """Retrieved schema document with fused relevance score."""

    document: SchemaDocument
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0


class HybridRetriever:
    """Combines FAISS dense retrieval and BM25 sparse retrieval."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        alpha: float = 0.6,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        self.embedding_provider = embedding_provider or EmbeddingProvider()
        self.alpha = alpha
        self.chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.vector_store = FAISSVectorStore(dimension=self.embedding_provider.dimension)
        self.bm25 = BM25Retriever()
        self._indexed_docs: list[SchemaDocument] = []

    def index_documents(self, documents: list[SchemaDocument]) -> int:
        """Chunk and index documents into both FAISS and BM25."""
        chunks = self.chunker.chunk_documents(documents)
        self._indexed_docs = chunks
        if not chunks:
            return 0

        embeddings = self.embedding_provider.embed_texts([c.content for c in chunks])
        self.vector_store = FAISSVectorStore(dimension=self.embedding_provider.dimension)
        self.vector_store.add_documents(chunks, embeddings)
        self.bm25.fit(chunks)
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 8) -> list[RetrievedDocument]:
        """Retrieve top_k schema documents using normalized score fusion."""
        if not self._indexed_docs or top_k <= 0:
            return []

        n_candidates = min(len(self._indexed_docs), max(top_k * 2, 10))
        q_emb = self.embedding_provider.embed_query(query)
        dense_hits = self.vector_store.search(q_emb, top_k=n_candidates)
        bm25_hits = self.bm25.search(query, top_k=n_candidates)

        dense_map = self._normalize_scores(dense_hits)
        bm25_map = self._normalize_scores(bm25_hits)
        doc_by_id = {d.doc_id: d for d in self._indexed_docs}

        all_ids = set(dense_map.keys()) | set(bm25_map.keys())
        fused: list[RetrievedDocument] = []
        for doc_id in all_ids:
            d_score = dense_map.get(doc_id, 0.0)
            b_score = bm25_map.get(doc_id, 0.0)
            combined = self.alpha * d_score + (1.0 - self.alpha) * b_score
            fused.append(
                RetrievedDocument(
                    document=doc_by_id[doc_id],
                    score=round(combined, 6),
                    dense_score=round(d_score, 6),
                    bm25_score=round(b_score, 6),
                )
            )

        fused.sort(key=lambda r: r.score, reverse=True)
        return fused[:top_k]

    @staticmethod
    def _normalize_scores(
        hits: list[tuple[SchemaDocument, float]],
    ) -> dict[str, float]:
        if not hits:
            return {}
        raw = [max(0.0, score) for _, score in hits]
        max_s = max(raw)
        if max_s <= 0.0:
            return {doc.doc_id: 0.0 for doc, _ in hits}
        return {doc.doc_id: max(0.0, score) / max_s for doc, score in hits}
