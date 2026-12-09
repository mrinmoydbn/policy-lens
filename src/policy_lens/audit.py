"""Run retrieval, generation, and citation verification for a policy audit."""

from time import perf_counter
from uuid import uuid4

from .qa import AnswerGenerator, GenerationResult, verify_citations
from .retrieval import HybridRetriever, RetrievalMode
from .schemas import AuditQueryResponse, QueryTelemetry


def run_audit(
    retriever: HybridRetriever,
    generator: AnswerGenerator,
    *,
    policy_name: str,
    question: str,
    mode: RetrievalMode,
    top_k: int,
    started: float | None = None,
) -> AuditQueryResponse:
    retrieval_started = perf_counter()
    started = retrieval_started if started is None else started
    hits, trace = retriever.retrieve(question, mode, top_k=top_k)
    retrieval_elapsed = (perf_counter() - retrieval_started) * 1000
    rerank_ms = trace.stage_latencies_ms.get("rerank", 0.0)

    generation = GenerationResult()
    generation_ms = 0.0
    if hits:
        generation_started = perf_counter()
        generation = generator.generate(question, hits)
        generation_ms = (perf_counter() - generation_started) * 1000
    answer = verify_citations(generation.answer, hits)
    return AuditQueryResponse(
        query_id=uuid4().hex,
        doc_id=retriever.index.doc_id,
        policy_name=policy_name,
        question=question,
        retrieval_mode=mode.value,
        answer=answer,
        retrieved_chunks=hits,
        debug_trace=trace,
        telemetry=QueryTelemetry(
            retrieval_ms=max(0.0, retrieval_elapsed - rerank_ms),
            rerank_ms=rerank_ms,
            generation_ms=generation_ms,
            total_ms=(perf_counter() - started) * 1000,
            prompt_tokens=generation.prompt_tokens,
            output_tokens=generation.output_tokens,
            estimated_cost_usd=generation.estimated_cost_usd,
            model_name=generator.model_name,
        ),
    )
