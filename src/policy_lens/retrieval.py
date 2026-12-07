"""Deterministic single-stage, fused, and reranked retrieval."""

from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Protocol

from .embeddings import EmbeddingProvider
from .indexing import HybridIndex
from .schemas import RetrievedChunk, RetrievalDebugTrace
from .tokenization import tokenize


class RetrievalMode(StrEnum):
    BM25_ONLY = "bm25_only"
    VECTOR_ONLY = "vector_only"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_RERANK = "hybrid_rerank"


class Reranker(Protocol):
    def score(self, query: str, candidates: Sequence[RetrievedChunk]) -> Mapping[str, float]: ...


class FlashRankReranker:
    """Load the TinyBERT model only when reranking is requested."""

    def __init__(self, cache_dir: Path = Path("storage/flashrank")) -> None:
        self.cache_dir = cache_dir
        self._ranker = None
        self._init_lock = Lock()

    def score(self, query: str, candidates: Sequence[RetrievedChunk]) -> Mapping[str, float]:
        from flashrank import Ranker, RerankRequest

        with self._init_lock:
            if self._ranker is None:
                self._ranker = Ranker(
                    model_name="ms-marco-TinyBERT-L-2-v2", cache_dir=str(self.cache_dir), max_length=512
                )
        passages = [
            {
                "id": item.chunk.chunk_id,
                "text": "\n".join(filter(None, (
                    item.chunk.section_title, item.chunk.clause_id, item.chunk.text
                ))),
            }
            for item in candidates
        ]
        ranked = self._ranker.rerank(RerankRequest(query=query, passages=passages))
        return {item["id"]: float(item["score"]) for item in ranked}


class LexicalReranker:
    """Score the fraction of distinct query terms present in each candidate."""

    def score(self, query: str, candidates: Sequence[RetrievedChunk]) -> Mapping[str, float]:
        terms = set(tokenize(query))
        scores = {}
        for item in candidates:
            chunk = item.chunk
            passage = " ".join(filter(None, (chunk.section_title, chunk.clause_id, chunk.text)))
            scores[chunk.chunk_id] = len(terms.intersection(tokenize(passage))) / max(len(terms), 1)
        return scores


def reciprocal_rank_fusion(
    bm25: Sequence[RetrievedChunk], vector: Sequence[RetrievedChunk], *, k: int = 60
) -> list[RetrievedChunk]:
    """Fuse two ranked lists using one-based ranks and stable chunk-ID ties."""
    if k < 0:
        raise ValueError("RRF k must be nonnegative")
    fused: dict[str, RetrievedChunk] = {}
    for source, ranking in (("bm25", bm25), ("vector", vector)):
        seen: set[str] = set()
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit.chunk.chunk_id
            if chunk_id in seen:
                raise ValueError(f"Duplicate chunk in {source} ranking: {chunk_id}")
            seen.add(chunk_id)
            current = fused.get(chunk_id, RetrievedChunk(chunk=hit.chunk))
            fused[chunk_id] = RetrievedChunk(
                chunk=current.chunk,
                bm25_score=hit.bm25_score if source == "bm25" else current.bm25_score,
                vector_score=hit.vector_score if source == "vector" else current.vector_score,
                rrf_score=(current.rrf_score or 0.0) + 1 / (k + rank),
                retrieval_sources=[*current.retrieval_sources, source],
            )
    return sorted(fused.values(), key=lambda item: (-item.rrf_score, item.chunk.chunk_id))


class HybridRetriever:
    def __init__(
        self,
        index: HybridIndex,
        provider: EmbeddingProvider,
        reranker: Reranker | None = None,
    ) -> None:
        self.index = index
        self.provider = provider
        self.reranker = FlashRankReranker() if reranker is None else reranker

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = RetrievalMode.HYBRID_RRF,
        *,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> tuple[list[RetrievedChunk], RetrievalDebugTrace]:
        mode = RetrievalMode(mode)
        if not query.strip() or not 1 <= top_k <= candidate_k or rrf_k < 0:
            raise ValueError("Provide a query, 1 <= top_k <= candidate_k, and rrf_k >= 0")

        bm25, vector, fused, reranked = [], [], [], []
        times: dict[str, float] = {}
        if mode != RetrievalMode.VECTOR_ONLY:
            start = perf_counter()
            bm25 = [
                RetrievedChunk(chunk=chunk, bm25_score=score, retrieval_sources=["bm25"])
                for chunk, score in self.index.bm25_search(query, candidate_k)
            ]
            times["bm25"] = (perf_counter() - start) * 1000
        if mode != RetrievalMode.BM25_ONLY:
            start = perf_counter()
            vector = [
                RetrievedChunk(chunk=chunk, vector_score=score, retrieval_sources=["vector"])
                for chunk, score in self.index.vector_search(query, self.provider, candidate_k)
            ]
            times["vector"] = (perf_counter() - start) * 1000

        if mode == RetrievalMode.BM25_ONLY:
            results = bm25
        elif mode == RetrievalMode.VECTOR_ONLY:
            results = vector
        else:
            start = perf_counter()
            fused = reciprocal_rank_fusion(bm25, vector, k=rrf_k)[:candidate_k]
            times["fusion"] = (perf_counter() - start) * 1000
            results = fused
            if mode == RetrievalMode.HYBRID_RERANK:
                start = perf_counter()
                scores = self.reranker.score(query, fused) if fused else {}
                if scores.keys() != {item.chunk.chunk_id for item in fused}:
                    raise ValueError("Reranker must return exactly one score per candidate")
                reranked = [
                    RetrievedChunk.model_validate({
                        **item.model_dump(), "rerank_score": float(scores[item.chunk.chunk_id])
                    })
                    for item in fused
                ]
                reranked.sort(key=lambda item: (-item.rerank_score, -item.rrf_score, item.chunk.chunk_id))
                times["rerank"] = (perf_counter() - start) * 1000
                results = reranked

        return results[:top_k], RetrievalDebugTrace(
            bm25_top_k=bm25,
            vector_top_k=vector,
            fused_top_k=fused,
            reranked_top_k=reranked,
            stage_latencies_ms=times,
        )
