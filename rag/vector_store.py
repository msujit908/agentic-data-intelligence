"""FAISS vector store for dense schema document retrieval."""

import faiss
import numpy as np

from rag.ingestion import SchemaDocument


class FAISSVectorStore:
    """In-memory FAISS inner-product index over normalized embeddings."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents: list[SchemaDocument] = []

    def add_documents(
        self, documents: list[SchemaDocument], embeddings: np.ndarray
    ) -> None:
        """Add documents and their corresponding embeddings to the FAISS index."""
        if not documents:
            return
        vecs = np.asarray(embeddings, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.shape[0] != len(documents):
            raise ValueError("Number of embeddings must match number of documents.")
        if vecs.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dim {vecs.shape[1]} != index dim {self.dimension}."
            )

        faiss.normalize_L2(vecs)
        self.index.add(vecs)
        self.documents.extend(documents)

    def search(
        self, query_embedding: np.ndarray, top_k: int = 5
    ) -> list[tuple[SchemaDocument, float]]:
        """Search the FAISS index and return (document, cosine_similarity) pairs."""
        if not self.documents or top_k <= 0:
            return []

        q = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(q)
        k = min(top_k, len(self.documents))
        scores, indices = self.index.search(q, k)

        results: list[tuple[SchemaDocument, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= idx < len(self.documents):
                results.append((self.documents[idx], float(score)))
        return results
