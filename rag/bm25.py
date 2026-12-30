"""BM25 sparse keyword retrieval for exact table and column matching."""

import re

from rank_bm25 import BM25Okapi

from rag.ingestion import SchemaDocument


def tokenize_identifier_aware(text: str) -> list[str]:
    """Tokenize text while splitting snake_case and camelCase identifiers."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    spaced = spaced.replace("_", " ").replace(".", " ")
    return re.findall(r"[a-z0-9]+", spaced.lower())


class BM25Retriever:
    """BM25 keyword index over SchemaDocuments."""

    def __init__(self) -> None:
        self.documents: list[SchemaDocument] = []
        self._bm25: BM25Okapi | None = None

    def fit(self, documents: list[SchemaDocument]) -> None:
        """Build BM25 index over provided documents."""
        self.documents = list(documents)
        if not self.documents:
            self._bm25 = None
            return
        corpus = [tokenize_identifier_aware(d.content) for d in self.documents]
        self._bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 5) -> list[tuple[SchemaDocument, float]]:
        """Return top-k documents ranked by BM25 score."""
        if not self.documents or self._bm25 is None or top_k <= 0:
            return []

        tokens = tokenize_identifier_aware(query)
        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: float(scores[i]), reverse=True
        )[:top_k]

        return [(self.documents[i], float(scores[i])) for i in ranked_indices]
