import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from policy_lens.embeddings import FastEmbedProvider, GeminiEmbeddingProvider, HashingEmbeddingProvider
from policy_lens.indexing import HybridIndex
from policy_lens.ingestion import pdf_document_id
from policy_lens.retrieval import (
    FlashRankReranker,
    HybridRetriever,
    LexicalReranker,
    RetrievalMode,
    reciprocal_rank_fusion,
)
from policy_lens.schemas import PolicyChunk, RetrievedChunk
from policy_lens.tokenization import tokenize


def make_chunk(chunk_id: str, text: str, clause: str | None = None, *, table: bool = False) -> PolicyChunk:
    return PolicyChunk(
        chunk_id=chunk_id, doc_id="policy", policy_name="Sample", page_number=1,
        section_title="Benefits", clause_id=clause, chunk_type="table" if table else "text",
        text=text, char_count=len(text),
    )


@pytest.fixture
def corpus() -> list[PolicyChunk]:
    return [
        make_chunk("cataract", "| Cataract | Limit ₹40,000 |", "4.1", table=True),
        make_chunk("lens", "Phacoemulsification and intraocular implant reimbursement."),
        make_chunk("dental", "Dental surgery is covered subject to an accident."),
        make_chunk("exclusion", "Waiting period applies for pre-existing disease.", "Excl 01"),
        make_chunk("ward", "General ward allowance above 10% is excluded.", "D.3"),
    ]


class FixtureEmbeddingProvider:
    """Fixed vectors let the test prescribe dense ranks for both failure cases."""

    identifier = "fixture:v1"

    def embed_documents(self, texts):
        return np.eye(len(texts), dtype=np.float32)

    def embed_query(self, query):
        return np.array(
            [0, 2, 3, 0, 1] if query == "cataract limit 40000" else [0, 3, 2, 0, 1],
            dtype=np.float32,
        )


@pytest.mark.parametrize(("query", "target", "misses"), [
    ("cataract limit 40000", "cataract", RetrievalMode.VECTOR_ONLY),
    ("is eye lens surgery covered?", "lens", RetrievalMode.BM25_ONLY),
])
def test_fusion_recovers_exact_and_semantic_hits(corpus, query, target, misses) -> None:
    provider = FixtureEmbeddingProvider()
    retriever = HybridRetriever(HybridIndex.build(corpus, provider), provider, LexicalReranker())
    solo, solo_trace = retriever.retrieve(query, misses, top_k=2, candidate_k=2)
    hybrid, trace = retriever.retrieve(query, RetrievalMode.HYBRID_RRF, top_k=2, candidate_k=2)
    assert target not in {hit.chunk.chunk_id for hit in solo}
    assert target in {hit.chunk.chunk_id for hit in hybrid}
    assert set(solo_trace.stage_latencies_ms) == {misses.value.removesuffix("_only")}
    assert trace.fused_top_k == hybrid
    assert set(trace.stage_latencies_ms) == {"bm25", "vector", "fusion"}
    assert all(latency >= 0 for latency in trace.stage_latencies_ms.values())
    assert not trace.reranked_top_k


def test_rrf_uses_one_based_ranks_and_chunk_ids_for_ties(corpus) -> None:
    a, b, c = corpus[:3]
    bm25 = [RetrievedChunk(chunk=a, bm25_score=2), RetrievedChunk(chunk=b, bm25_score=1)]
    vector = [RetrievedChunk(chunk=c, vector_score=0.8), RetrievedChunk(chunk=b, vector_score=0.5)]
    first, second, third = reciprocal_rank_fusion(bm25, vector)
    assert [hit.chunk for hit in (first, second, third)] == [b, a, c]
    assert first.rrf_score == pytest.approx(2 / 62)
    assert second.rrf_score == third.rrf_score == pytest.approx(1 / 61)
    assert first.retrieval_sources == ["bm25", "vector"]
    assert first.bm25_score == 1 and first.vector_score == 0.5


def test_reranker_resorts_fused_candidates_and_retains_trace(corpus) -> None:
    class FakeReranker:
        def score(self, query, candidates):
            assert query == "is eye lens surgery covered?"
            return {hit.chunk.chunk_id: float(rank) for rank, hit in enumerate(candidates)}

    provider = FixtureEmbeddingProvider()
    retriever = HybridRetriever(HybridIndex.build(corpus, provider), provider, FakeReranker())
    hits, trace = retriever.retrieve(
        "is eye lens surgery covered?", RetrievalMode.HYBRID_RERANK, top_k=1, candidate_k=2
    )
    assert [hit.chunk.chunk_id for hit in trace.fused_top_k] == ["dental", "lens"]
    assert [hit.chunk.chunk_id for hit in trace.reranked_top_k] == ["lens", "dental"]
    assert hits[0].rerank_score == 1
    assert trace.fused_top_k[0].rerank_score is None
    assert "rerank" in trace.stage_latencies_ms


def test_persistence_roundtrip_and_provider_compatibility(corpus, tmp_path: Path) -> None:
    provider = HashingEmbeddingProvider()
    index = HybridIndex.build(corpus, provider)
    path = index.save(tmp_path)
    assert path == tmp_path / "policy" / "index.npz"
    reopened = HybridIndex.load(path.parent)
    assert reopened.chunks == tuple(corpus)
    assert reopened.bm25_search("Excl01", 3) == index.bm25_search("Excl 01", 3)
    assert reopened.bm25_search("Excl 01", 3)[0][0].chunk_id == "exclusion"
    assert reopened.vector_search("₹40,000", provider, 5) == index.vector_search("₹40,000", provider, 5)
    with pytest.raises(ValueError, match="provider differs"):
        reopened.vector_search("Excl 01", HashingEmbeddingProvider(32), 3)


def test_tokenizer_preserves_policy_exact_matches() -> None:
    assert tokenize("Code- Excl 01, D.3, 5.2.1, ₹ 1,25,000 and 12.5 %") == [
        "code", "excl01", "d.3", "5.2.1", "₹125000", "125000", "and", "12.5%"
    ]


def test_flashrank_adapter_initializes_lazily_and_sends_source_context(monkeypatch, tmp_path) -> None:
    class FakeRanker:
        def __init__(self, *, model_name, cache_dir, max_length):
            calls.append((model_name, cache_dir, max_length))

        def rerank(self, request):
            assert request.query == "exclusions"
            assert request.passages == [{"id": "a", "text": "Benefits\nExcl 01\nWaiting period."}]
            return [{**request.passages[0], "score": np.float32(0.75)}]

    calls = []
    monkeypatch.setitem(sys.modules, "flashrank", SimpleNamespace(
        Ranker=FakeRanker, RerankRequest=SimpleNamespace
    ))
    reranker = FlashRankReranker(tmp_path)
    assert calls == []
    hits = [RetrievedChunk(chunk=make_chunk("a", "Waiting period.", "Excl 01"))]
    assert reranker.score("exclusions", hits) == {"a": 0.75}
    assert reranker.score("exclusions", hits) == {"a": 0.75}
    assert calls == [("ms-marco-TinyBERT-L-2-v2", str(tmp_path), 512)]


def test_fastembed_loads_lazily_and_normalizes_distinct_embedding_calls(monkeypatch, tmp_path) -> None:
    class FakeTextEmbedding:
        def __init__(self, *, model_name, cache_dir):
            calls.append((model_name, cache_dir))

        def passage_embed(self, texts):
            calls.append(("passage", list(texts)))
            yield [3, 4]
            yield [0, 2]

        def query_embed(self, texts):
            calls.append(("query", list(texts)))
            yield [-2, 0]

    calls = []
    monkeypatch.delenv("FASTEMBED_MODEL", raising=False)
    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=FakeTextEmbedding))
    provider = FastEmbedProvider(cache_dir=tmp_path)
    assert provider.identifier == "fastembed:BAAI/bge-small-en-v1.5"
    assert provider.embed_documents([]).shape == (0, 0)
    assert not calls
    documents = provider.embed_documents(["one", "two"])
    query = provider.embed_query("query")
    np.testing.assert_allclose(documents, [[0.6, 0.8], [0, 1]])
    np.testing.assert_allclose(query, [-1, 0])
    assert documents.dtype == query.dtype == np.float32
    assert calls == [
        ("BAAI/bge-small-en-v1.5", str(tmp_path)), ("passage", ["one", "two"]), ("query", ["query"]),
    ]
    monkeypatch.setenv("FASTEMBED_MODEL", "custom/model")
    assert FastEmbedProvider().identifier == "fastembed:custom/model"


def test_index_cache_reuses_pdf_and_provider_and_honors_rebuild(monkeypatch, tmp_path) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import ingest_and_query as cli

    class CountingProvider(HashingEmbeddingProvider):
        document_calls = 0

        def embed_documents(self, texts):
            self.document_calls += 1
            return super().embed_documents(texts)

    def ingest(path):
        ingested.append(path)
        chunk = make_chunk("a", "Waiting period.")
        return [chunk.model_copy(update={"doc_id": pdf_document_id(path)})]

    ingested = []
    monkeypatch.setattr(cli, "ingest_pdf", ingest)
    pdf = tmp_path / "policy.pdf"
    pdf.write_bytes(b"first revision")
    storage = tmp_path / "indexes"
    provider = CountingProvider(32)
    original, path, reused = cli.load_or_build_index(pdf, provider, storage)
    assert path.is_file() and not reused
    reopened, same_path, reused = cli.load_or_build_index(pdf, provider, storage)
    assert (same_path, reused) == (path, True)
    assert reopened.chunks == original.chunks
    assert provider.document_calls == len(ingested) == 1

    _, rebuilt_path, reused = cli.load_or_build_index(pdf, provider, storage, rebuild=True)
    assert (rebuilt_path, reused) == (path, False)
    assert provider.document_calls == len(ingested) == 2

    other = CountingProvider(64)
    _, other_path, reused = cli.load_or_build_index(pdf, other, storage)
    assert other_path != path and not reused
    assert other.document_calls == 1
    assert cli.load_or_build_index(pdf, provider, storage)[1:] == (path, True)
    assert provider.document_calls == 2

    pdf.write_bytes(b"second revision")
    _, updated_path, reused = cli.load_or_build_index(pdf, provider, storage)
    assert updated_path != path and not reused
    assert provider.document_calls == 3


@pytest.mark.parametrize(("retry_delay", "expected_sleep"), [(None, 1), ("11.250s", 11.25), ("bad", 1)])
def test_gemini_batches_with_retrieval_tasks_and_retries_offline(
    monkeypatch, retry_delay, expected_sleep
) -> None:
    from google import genai
    from google.genai.errors import APIError

    calls = []
    delays = []

    def embed_content(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise APIError(429, {"error": {
                "message": "rate limit",
                "status": "RESOURCE_EXHAUSTED",
                "details": [{
                    "@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay,
                }],
            }})
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1, 2]) for _ in kwargs["contents"]]
        )

    monkeypatch.setattr(genai, "Client", lambda **_: SimpleNamespace(
        models=SimpleNamespace(embed_content=embed_content)
    ))
    monkeypatch.setattr("policy_lens.embeddings.time.sleep", delays.append)
    provider = GeminiEmbeddingProvider(api_key="unused", batch_size=2)
    assert provider.embed_documents(["one", "two", "three"]).shape == (3, 2)
    assert provider.embed_query("query").tolist() == [1, 2]
    assert delays == [expected_sleep]
    assert [call["contents"] for call in calls] == [
        ["one", "two"], ["one", "two"], ["three"], ["query"]
    ]
    assert [call["config"]["task_type"] for call in calls] == [
        "RETRIEVAL_DOCUMENT", "RETRIEVAL_DOCUMENT", "RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY",
    ]


def test_gemini_paces_items_across_document_batches_and_queries(monkeypatch) -> None:
    from google import genai

    now = 0.0
    calls = []

    def sleep(delay):
        nonlocal now
        now += delay

    def embed_content(*, contents, **_):
        calls.append((now, len(contents)))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1, 2]) for _ in contents])

    monkeypatch.setattr(genai, "Client", lambda **_: SimpleNamespace(
        models=SimpleNamespace(embed_content=embed_content)
    ))
    monkeypatch.setattr("policy_lens.embeddings.time.monotonic", lambda: now)
    monkeypatch.setattr("policy_lens.embeddings.time.sleep", sleep)
    provider = GeminiEmbeddingProvider(api_key="unused", max_items_per_minute=3)
    provider.embed_documents(["one", "two", "three", "four", "five"])
    provider.embed_query("query")
    assert calls == [(0.0, 3), (60.0, 2), (60.0, 1)]
