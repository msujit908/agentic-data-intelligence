"""Embedding generation with Sentence Transformers and lightweight deterministic fallback."""

import hashlib
import re

import numpy as np


class EmbeddingProvider:
    """Generates L2-normalized dense embeddings for schema documents and queries."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_local_transformer: bool = False,
        fallback_dim: int = 256,
    ) -> None:
        self.model_name = model_name
        self.fallback_dim = fallback_dim
        self._model = None

        if use_local_transformer:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(model_name)
            except Exception:
                self._model = None

    @property
    def dimension(self) -> int:
        """Return embedding vector dimensionality."""
        if self._model is not None:
            return int(self._model.get_sentence_embedding_dimension())
        return self.fallback_dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of strings into L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        if self._model is not None:
            vecs = self._model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        return np.vstack([self._hash_embed(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 1D L2-normalized float32 vector."""
        return self.embed_texts([query])[0]

    def _hash_embed(self, text: str) -> np.ndarray:
        """Deterministic feature-hashing embedding over word and character n-grams."""
        vec = np.zeros(self.fallback_dim, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
        features: list[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                features.extend(tok[i : i + 3] for i in range(len(tok) - 2))

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.fallback_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec
