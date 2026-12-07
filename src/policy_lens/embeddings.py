"""Interchangeable local and Gemini embedding providers."""

import os
import re
import time
from collections import deque
from collections.abc import Mapping, Sequence
from hashlib import blake2b
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Protocol

import httpx
import numpy as np
from numpy.typing import NDArray

from .tokenization import tokenize

if TYPE_CHECKING:
    from fastembed import TextEmbedding


EmbeddingMatrix = NDArray[np.float32]
DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"


def normalize_vectors(vectors: EmbeddingMatrix) -> EmbeddingMatrix:
    norms = np.linalg.norm(vectors.astype(np.float64), axis=-1, keepdims=True)
    return (vectors / np.where(norms == 0, 1, norms)).astype(np.float32)


class EmbeddingProvider(Protocol):
    @property
    def identifier(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingMatrix: ...

    def embed_query(self, text: str) -> EmbeddingMatrix: ...


class FastEmbedProvider:
    """Generate semantic embeddings locally with a lazily loaded ONNX model."""

    def __init__(self, *, model: str | None = None, cache_dir: Path | None = None) -> None:
        self.model = model or os.getenv("FASTEMBED_MODEL") or DEFAULT_FASTEMBED_MODEL
        self.cache_dir = cache_dir
        self._embedder: TextEmbedding | None = None
        self._init_lock = Lock()

    @property
    def identifier(self) -> str:
        return f"fastembed:{self.model}"

    def _get_embedder(self) -> "TextEmbedding":
        with self._init_lock:
            if self._embedder is None:
                from fastembed import TextEmbedding

                options = {"cache_dir": str(self.cache_dir)} if self.cache_dir is not None else {}
                self._embedder = TextEmbedding(model_name=self.model, **options)
            return self._embedder

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingMatrix:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = list(self._get_embedder().passage_embed(texts))
        if len(vectors) != len(texts):
            raise ValueError("FastEmbed returned the wrong number of document embeddings")
        return normalize_vectors(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, text: str) -> EmbeddingMatrix:
        vectors = list(self._get_embedder().query_embed([text]))
        if len(vectors) != 1:
            raise ValueError("FastEmbed must return one query embedding")
        return normalize_vectors(np.asarray(vectors[0], dtype=np.float32))


class HashingEmbeddingProvider:
    """Signed feature hashing for offline smoke tests and CI."""

    def __init__(self, dimensions: int = 2048) -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    @property
    def identifier(self) -> str:
        return f"hashing:blake2b-v1:{self.dimensions}"

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingMatrix:
        vectors = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in zip(vectors, texts, strict=True):
            for token in tokenize(text):
                digest = blake2b(token.encode("utf-8"), digest_size=8).digest()
                column = int.from_bytes(digest, "little") % self.dimensions
                row[column] += -1 if digest[-1] & 128 else 1
        return vectors

    def embed_query(self, text: str) -> EmbeddingMatrix:
        return self.embed_documents([text])[0]


def _retry_delay(details: object) -> float:
    """Read the protobuf JSON duration in a Gemini RetryInfo response."""
    if not isinstance(details, Mapping):
        return 0.0
    payload = details.get("error", details)
    entries = payload.get("details") if isinstance(payload, Mapping) else None
    if not isinstance(entries, list):
        return 0.0
    for entry in entries:
        if isinstance(entry, Mapping) and entry.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
            delay = entry.get("retryDelay")
            if isinstance(delay, str) and re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,9})?s", delay):
                return float(delay[:-1])
    return 0.0


class GeminiEmbeddingProvider:
    """Embed document batches and queries with separate Gemini retrieval tasks."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int = 32,
        max_attempts: int = 4,
        max_items_per_minute: int = 80,
    ) -> None:
        from google import genai
        from google.genai.types import HttpOptions

        if not 1 <= batch_size <= 100 or max_attempts < 1 or max_items_per_minute < 1:
            raise ValueError("batch_size must be in [1, 100] and retry and pacing limits must be positive")
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Set GEMINI_API_KEY before using Gemini embeddings")
        self.model = model or os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        self.batch_size = min(batch_size, max_items_per_minute)
        self.max_attempts = max_attempts
        self.max_items_per_minute = max_items_per_minute
        self._batches: deque[tuple[float, int]] = deque()
        self._pacing_lock = Lock()
        self._client = genai.Client(
            api_key=api_key,
            http_options=HttpOptions(timeout=30_000, retry_options={"attempts": 1}),
        )

    @property
    def identifier(self) -> str:
        return f"gemini:{self.model}"

    def _pace(self, items: int) -> None:
        with self._pacing_lock:
            while True:
                now = time.monotonic()
                while self._batches and now - self._batches[0][0] >= 60:
                    self._batches.popleft()
                if sum(count for _, count in self._batches) + items <= self.max_items_per_minute:
                    self._batches.append((now, items))
                    return
                time.sleep(self._batches[0][0] + 60 - now)

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai.errors import APIError

        for attempt in range(self.max_attempts):
            self._pace(len(texts))
            try:
                response = self._client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config={"task_type": task_type},
                )
                break
            except (APIError, httpx.TransportError) as error:
                retryable = not isinstance(error, APIError) or error.code in {
                    408, 429, 500, 502, 503, 504,
                }
                if not retryable or attempt + 1 == self.max_attempts:
                    raise
                delay = _retry_delay(error.details) if isinstance(error, APIError) and error.code == 429 else 0
                time.sleep(max(min(2**attempt, 8), delay))

        embeddings = response.embeddings or []
        if len(embeddings) != len(texts) or any(not embedding.values for embedding in embeddings):
            raise ValueError("Gemini returned missing embeddings")
        return [embedding.values for embedding in embeddings]

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingMatrix:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        values: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            values.extend(self._embed_batch(
                list(texts[start:start + self.batch_size]), "RETRIEVAL_DOCUMENT"
            ))
        return np.asarray(values, dtype=np.float32)

    def embed_query(self, text: str) -> EmbeddingMatrix:
        return np.asarray(self._embed_batch([text], "RETRIEVAL_QUERY")[0], dtype=np.float32)
