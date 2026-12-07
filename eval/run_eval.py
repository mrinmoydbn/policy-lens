"""Run the policy-lens retrieval benchmark and optionally evaluate grounded QA."""

import argparse
import math
import sys
from pathlib import Path
from time import perf_counter, sleep

from dotenv import load_dotenv
from google.genai.errors import APIError

from policy_lens.embeddings import DEFAULT_FASTEMBED_MODEL, FastEmbedProvider, HashingEmbeddingProvider, _retry_delay
from policy_lens.evaluation import MODES, TOP_K, QARun, RetrievalRun, load_questions, render_report, score_retrieval
from policy_lens.qa import GeminiAnswerGenerator, GenerationFailed, GeneratorNotConfigured, MockAnswerGenerator, verify_citations
from policy_lens.retrieval import FlashRankReranker, HybridRetriever, LexicalReranker, RetrievalMode


ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    # The direct script entry point otherwise searches eval/ instead of the repository root.
    sys.path.insert(0, str(ROOT))

from scripts.ingest_and_query import load_or_build_index


def generate_with_retry(generator, question, hits, *, max_attempts=4):
    for attempt in range(1, max_attempts + 1):
        try:
            return generator.generate(question, hits)
        except GenerationFailed as error:
            cause = error.__cause__
            if not isinstance(cause, APIError) or cause.code != 429 or attempt == max_attempts:
                raise
            delay = max(2**attempt, _retry_delay(cause.details))
            print(f"Gemini rate limited the request. Retrying in {delay:g}s.", flush=True)
            sleep(delay)


def run_benchmark(questions, *, storage: Path, dry_run: bool, with_qa: bool, delay: float):
    if dry_run:
        provider, ranker = HashingEmbeddingProvider(), LexicalReranker()
        generator = MockAnswerGenerator()
        ranker_name = "Lexical"
    else:
        provider = FastEmbedProvider(model=DEFAULT_FASTEMBED_MODEL, cache_dir=storage / "fastembed")
        ranker = FlashRankReranker(storage / "flashrank")
        generator = GeminiAnswerGenerator() if with_qa else None
        ranker_name = "FlashRank TinyBERT"

    retrievers = {}
    for filename in sorted({question.pdf_filename for question in questions}):
        print(f"Preparing {filename}", flush=True)
        index, _, _ = load_or_build_index(ROOT / "data" / "policies" / filename, provider, storage)
        policy_questions = [question for question in questions if question.pdf_filename == filename]
        for question in policy_questions:
            for target in question.evidence_targets:
                if not any(target.matches(chunk) for chunk in index.chunks):
                    raise ValueError(f"{question.id} has an evidence target absent from the index: {target.label()}")
        retrievers[filename] = HybridRetriever(index, provider, ranker)

    # Warm the shared ONNX models and vector/rerank path before collecting any latencies.
    first = questions[0]
    retrievers[first.pdf_filename].retrieve(first.question, RetrievalMode.HYBRID_RERANK, top_k=TOP_K)
    retrieval_runs, qa_runs = [], []
    generated = False
    for position, question in enumerate(questions, start=1):
        print(f"[{position}/{len(questions)}] {question.id}", flush=True)
        retriever = retrievers[question.pdf_filename]
        for mode in MODES:
            started = perf_counter()
            hits, _ = retriever.retrieve(question.question, mode, top_k=TOP_K)
            retrieval_ms = (perf_counter() - started) * 1_000
            retrieval_runs.append(RetrievalRun(question, mode, hits, retrieval_ms, score_retrieval(question, hits)))
            if mode is not RetrievalMode.HYBRID_RERANK or generator is None:
                continue
            if with_qa and generated and hits and delay:
                sleep(delay)
            started = perf_counter()
            try:
                generation = generate_with_retry(generator, question.question, hits)
            except GenerationFailed as error:
                raise GenerationFailed(f"{question.id}: {error}") from error
            verified = verify_citations(generation.answer, hits)
            qa_ms = (perf_counter() - started) * 1_000
            qa_runs.append(QARun(question, verified, retrieval_ms + qa_ms, generation.estimated_cost_usd))
            generated |= bool(hits)
    return render_report(
        retrieval_runs, qa_runs, embedding=provider.identifier, reranker=ranker_name,
        generator=generator.model_name if generator else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retrieval-only", action="store_true", help="Run local retrieval only (default)")
    mode.add_argument("--with-qa", action="store_true", help="Add live Gemini QA on hybrid rerank results")
    mode.add_argument("--dry-run", action="store_true", help="Run retrieval and stub QA offline without model weights")
    parser.add_argument("--delay", type=float, default=5.0, help="Seconds between live Gemini questions (default: 5)")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "results.md")
    parser.add_argument("--storage", type=Path, default=ROOT / "storage")
    args = parser.parse_args()
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be a finite, nonnegative number")
    if args.with_qa:
        import os

        load_dotenv(ROOT / ".env")
        if not os.getenv("GEMINI_API_KEY"):
            parser.error("Set GEMINI_API_KEY before running --with-qa")

    try:
        report = run_benchmark(
            load_questions(ROOT / "eval" / "questions.json"),
            storage=args.storage, dry_run=args.dry_run, with_qa=args.with_qa, delay=args.delay,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    except (OSError, ValueError, GenerationFailed, GeneratorNotConfigured) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
