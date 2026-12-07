"""Build a local policy index and compare all four retrieval modes."""

import argparse
import os
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

from dotenv import load_dotenv

from policy_lens.embeddings import (
    EmbeddingProvider,
    FastEmbedProvider,
    GeminiEmbeddingProvider,
    HashingEmbeddingProvider,
)
from policy_lens.indexing import HybridIndex
from policy_lens.ingestion import DEFAULT_CHUNK_SIZE, INGESTION_VERSION, ingest_pdf, pdf_document_id
from policy_lens.retrieval import FlashRankReranker, HybridRetriever, LexicalReranker, RetrievalMode


def load_or_build_index(
    pdf: Path, provider: EmbeddingProvider, storage: Path, *, rebuild: bool = False
) -> tuple[HybridIndex, Path, bool]:
    doc_id = pdf_document_id(pdf)
    signature = f"{INGESTION_VERSION}:{DEFAULT_CHUNK_SIZE}:{provider.identifier}"
    cache_root = storage / "indexes" / sha256(signature.encode()).hexdigest()[:24]
    index_path = cache_root / doc_id / "index.npz"
    if not rebuild:
        try:
            index = HybridIndex.load(index_path.parent)
        except (FileNotFoundError, BadZipFile, ValueError, KeyError, EOFError):
            pass
        else:
            if index.doc_id == doc_id and index.embedding_identifier == provider.identifier:
                return index, index_path, True

    chunks = ingest_pdf(pdf)
    if chunks[0].doc_id != doc_id or pdf_document_id(pdf) != doc_id:
        raise ValueError("The PDF changed during ingestion. Run the command again.")
    index = HybridIndex.build(chunks, provider)
    return index, index.save(cache_root), False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Path to a policy PDF")
    parser.add_argument("query", help="Search query")
    embedding_choices = ("fastembed", "hashing", "gemini")
    parser.add_argument(
        "--embedding", choices=embedding_choices,
        help="Dense embedding provider (default: fastembed; override via EMBEDDING_PROVIDER or this flag)",
    )
    parser.add_argument("--reranker", choices=("flashrank", "lexical"), default="flashrank")
    parser.add_argument("--storage", type=Path, default=Path("storage"))
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the cached index for this PDF and provider")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"PDF file not found: {args.pdf}")
    if not args.query.strip() or not 1 <= args.top_k <= args.candidate_k:
        parser.error("Provide a query and 1 <= --top-k <= --candidate-k")

    load_dotenv()
    embedding = args.embedding or os.getenv("EMBEDDING_PROVIDER") or "fastembed"
    if embedding not in embedding_choices:
        parser.error(f"EMBEDDING_PROVIDER must be one of {', '.join(embedding_choices)}")
    try:
        if embedding == "fastembed":
            provider = FastEmbedProvider(cache_dir=args.storage / "fastembed")
        elif embedding == "gemini":
            provider = GeminiEmbeddingProvider()
        else:
            provider = HashingEmbeddingProvider()
        index, index_path, reused = load_or_build_index(
            args.pdf, provider, args.storage, rebuild=args.rebuild
        )
    except ValueError as error:
        parser.error(str(error))
    reranker = (
        FlashRankReranker(args.storage / "flashrank")
        if args.reranker == "flashrank"
        else LexicalReranker()
    )
    retriever = HybridRetriever(index, provider, reranker)

    if reused:
        print(f"Reusing index at {index_path}")
    else:
        table_count = sum(chunk.chunk_type == "table" for chunk in index.chunks)
        print(f"Indexed {len(index.chunks)} chunks ({table_count} tables)")
        print(f"Saved index to {index_path}")
    for mode in RetrievalMode:
        hits, trace = retriever.retrieve(
            args.query, mode, top_k=args.top_k, candidate_k=args.candidate_k
        )
        timings = ", ".join(f"{stage} {ms:.1f} ms" for stage, ms in trace.stage_latencies_ms.items())
        print(f"\n{mode.value} ({timings})")
        if not hits:
            print("  No results")
        for rank, hit in enumerate(hits, start=1):
            chunk = hit.chunk
            clause = f" | {chunk.clause_id}" if chunk.clause_id else ""
            scores = {
                "bm25": hit.bm25_score, "cosine": hit.vector_score,
                "rrf": hit.rrf_score, "rerank": hit.rerank_score,
            }
            score_text = ", ".join(f"{name}={score:.4f}" for name, score in scores.items() if score is not None)
            print(f"  {rank}. Page {chunk.page_number} | {chunk.section_title}{clause} | {chunk.chunk_type}")
            print(f"     {score_text}")
            if chunk.chunk_type == "table":
                rows = chunk.text.splitlines()
                for row in rows[:6]:
                    print(f"     {row}")
                if len(rows) > 6:
                    print(f"     ... {len(rows) - 6} more rows in the index")
            else:
                excerpt = " ".join(chunk.text.split())
                print(f"     {excerpt[:220]}{'...' if len(excerpt) > 220 else ''}")


if __name__ == "__main__":
    # Windows console redirection may use a code page that cannot represent ₹.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    main()
