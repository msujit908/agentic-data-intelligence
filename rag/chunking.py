"""Document chunking utilities for schema RAG."""

from rag.ingestion import SchemaDocument


class DocumentChunker:
    """Splits long SchemaDocuments into overlapping word-bounded chunks."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_documents(self, docs: list[SchemaDocument]) -> list[SchemaDocument]:
        """Split documents exceeding chunk_size words while preserving metadata."""
        chunks: list[SchemaDocument] = []
        step = self.chunk_size - self.chunk_overlap

        for doc in docs:
            words = doc.content.split()
            if len(words) <= self.chunk_size:
                chunks.append(doc)
                continue

            for idx, start in enumerate(range(0, len(words), step)):
                segment = " ".join(words[start : start + self.chunk_size])
                chunks.append(
                    SchemaDocument(
                        doc_id=f"{doc.doc_id}#chunk{idx}",
                        table_name=doc.table_name,
                        doc_type=doc.doc_type,
                        content=segment,
                        metadata={**doc.metadata, "chunk_index": idx},
                    )
                )
                if start + self.chunk_size >= len(words):
                    break

        return chunks
