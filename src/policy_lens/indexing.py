"""Persist policy chunks and NumPy vectors, and rebuild BM25 locally on load."""

import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from pydantic import TypeAdapter
from rank_bm25 import BM25Okapi

from .embeddings import EmbeddingMatrix, EmbeddingProvider, normalize_vectors
from .schemas import PolicyChunk
from .tokenization import tokenize


_CHUNKS = TypeAdapter(list[PolicyChunk])
_FORMAT_VERSION = 1


class HybridIndex:
    """BM25 corpus and cosine matrix for a single policy document."""

    def __init__(
        self,
        chunks: Sequence[PolicyChunk],
        vectors: EmbeddingMatrix,
        embedding_identifier: str,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty policy")
        self.doc_id = chunks[0].doc_id
        if any(chunk.doc_id != self.doc_id for chunk in chunks):
            raise ValueError("An index must contain a single document")
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("Chunk IDs must be unique")
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or not vectors.shape[1]:
            raise ValueError("Expected one nonempty vector per chunk")
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain finite values")

        self.chunks = tuple(chunks)
        self.embedding_identifier = embedding_identifier
        self._vectors = vectors.copy()
        self._unit_vectors = normalize_vectors(vectors)
        corpus = [
            tokenize(" ".join(filter(None, (chunk.section_title, chunk.clause_id, chunk.text))))
            for chunk in chunks
        ]
        self._terms = [set(tokens) for tokens in corpus]
        self._bm25 = BM25Okapi(corpus) if any(corpus) else None

    @classmethod
    def build(cls, chunks: Sequence[PolicyChunk], provider: EmbeddingProvider) -> "HybridIndex":
        if not chunks:
            raise ValueError("Cannot index an empty policy")
        passages = [
            "\n".join(filter(None, (chunk.section_title, chunk.clause_id, chunk.text)))
            for chunk in chunks
        ]
        vectors = np.asarray(provider.embed_documents(passages), dtype=np.float32)
        return cls(chunks, vectors, provider.identifier)

    def bm25_search(self, query: str, limit: int) -> list[tuple[PolicyChunk, float]]:
        terms = tokenize(query)
        if not terms or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(terms)
        query_terms = set(terms)
        return self._rank(
            [(chunk, float(score)) for chunk, score, terms in zip(
                self.chunks, scores, self._terms, strict=True
            ) if query_terms & terms],
            limit,
        )

    def vector_search(
        self, query: str, provider: EmbeddingProvider, limit: int
    ) -> list[tuple[PolicyChunk, float]]:
        if provider.identifier != self.embedding_identifier:
            raise ValueError("Query embedding provider differs from the indexed provider")
        vector = np.asarray(provider.embed_query(query), dtype=np.float32)
        if vector.shape != (self._vectors.shape[1],) or not np.isfinite(vector).all():
            raise ValueError("Query embedding shape or values are invalid")
        if not np.any(vector):
            return []
        scores = self._unit_vectors @ normalize_vectors(vector)
        return self._rank(
            [(chunk, float(score)) for chunk, score in zip(self.chunks, scores, strict=True)],
            limit,
        )

    @staticmethod
    def _rank(results: list[tuple[PolicyChunk, float]], limit: int) -> list[tuple[PolicyChunk, float]]:
        return sorted(results, key=lambda item: (-item[1], item[0].chunk_id))[:limit]

    def save(self, storage_root: Path = Path("storage")) -> Path:
        if not self.doc_id.isascii() or not self.doc_id.replace("-", "").replace("_", "").isalnum():
            raise ValueError("doc_id must contain only ASCII letters, digits, hyphens, or underscores")
        target = storage_root / self.doc_id / "index.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        metadata = json.dumps({
            "version": _FORMAT_VERSION,
            "embedding_identifier": self.embedding_identifier,
            "chunks": _CHUNKS.dump_python(list(self.chunks), mode="json"),
        }, ensure_ascii=False).encode("utf-8")
        with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
            try:
                np.savez(handle, metadata=np.frombuffer(metadata, dtype=np.uint8), vectors=self._vectors)
                handle.close()
                temporary_path.replace(target)
            finally:
                handle.close()
                temporary_path.unlink(missing_ok=True)
        return target

    @classmethod
    def load(cls, directory: Path) -> "HybridIndex":
        """Load a saved document directory without calling an embedding provider."""
        with np.load(directory / "index.npz", allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].tobytes())
            if metadata["version"] != _FORMAT_VERSION:
                raise ValueError("Unsupported index format")
            return cls(
                _CHUNKS.validate_python(metadata["chunks"], strict=True),
                archive["vectors"],
                metadata["embedding_identifier"],
            )
