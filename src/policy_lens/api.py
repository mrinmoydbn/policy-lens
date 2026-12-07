"""Local FastAPI backend for policy ingestion, grounded QA, and history."""

import os
from contextlib import asynccontextmanager
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4
from zipfile import BadZipFile

import httpx
import pymupdf as fitz
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile, status
from fastapi import Path as RoutePath
from google.genai.errors import APIError
from pdfminer.pdfexceptions import PDFException
from pydantic import Field, StringConstraints

from .embeddings import EmbeddingProvider, FastEmbedProvider, GeminiEmbeddingProvider, HashingEmbeddingProvider
from .indexing import HybridIndex
from .ingestion import ingest_pdf, pdf_document_id
from .qa import (
    AnswerGenerator,
    GeminiAnswerGenerator,
    GenerationFailed,
    GenerationResult,
    GeneratorNotConfigured,
    verify_citations,
)
from .retrieval import FlashRankReranker, HybridRetriever, Reranker, RetrievalMode
from .schemas import AuditQueryResponse, PolicyChunk, QueryTelemetry, StrictModel
from .storage import HistoryEntry, PolicyRecord, SQLiteStore, utc_timestamp


_DOC_ID_PATTERN = r"^[a-f0-9]{24}$"
_QUERY_ID_PATTERN = r"^[a-f0-9]{32}$"
_MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class QueryRequest(StrictModel):
    doc_id: str = Field(pattern=_DOC_ID_PATTERN)
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    retrieval_mode: RetrievalMode = Field(default=RetrievalMode.HYBRID_RERANK, strict=False)
    top_k: int = Field(default=5, ge=1, le=20)


class HealthResponse(StrictModel):
    status: Literal["ok"] = "ok"
    model_name: str
    indexed_policy_count: int
    embedding_provider: str


def _configured_provider(storage: Path) -> EmbeddingProvider:
    provider_name = os.getenv("EMBEDDING_PROVIDER") or "fastembed"
    if provider_name == "fastembed":
        return FastEmbedProvider(cache_dir=storage / "fastembed")
    if provider_name == "hashing":
        return HashingEmbeddingProvider()
    if provider_name == "gemini":
        return GeminiEmbeddingProvider()
    raise ValueError("EMBEDDING_PROVIDER must be fastembed, hashing, or gemini.")


def _save_pdf(file: UploadFile, target: Path, max_bytes: int) -> None:
    if file.size is not None and file.size > max_bytes:
        raise HTTPException(413, "PDF exceeds the upload size limit.")
    prefix = file.file.read(1024)
    if len(prefix) > max_bytes:
        raise HTTPException(413, "PDF exceeds the upload size limit.")
    if b"%PDF-" not in prefix:
        raise HTTPException(415, "Upload a PDF document.")
    written = len(prefix)
    with target.open("wb") as handle:
        handle.write(prefix)
        while block := file.file.read(1024 * 1024):
            written += len(block)
            if written > max_bytes:
                raise HTTPException(413, "PDF exceeds the upload size limit.")
            handle.write(block)


def _parse_pdf(path: Path, policy_name: str) -> tuple[list[PolicyChunk], int]:
    try:
        # A failed native open can keep a file handle alive through its traceback on Windows.
        with fitz.open(stream=path.read_bytes(), filetype="pdf") as pdf:
            if not pdf.is_pdf or pdf.needs_pass or not pdf.page_count:
                raise ValueError("Expected an unencrypted, nonempty PDF.")
            page_count = pdf.page_count
        chunks = ingest_pdf(path, policy_name=policy_name)
    except (fitz.FileDataError, PDFException, ValueError) as error:
        raise HTTPException(422, "PDF is unreadable, encrypted, or lacks searchable policy text.") from error
    return chunks, page_count


def create_app(
    *,
    storage_dir: Path | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    reranker: Reranker | None = None,
    generator: AnswerGenerator | None = None,
    max_upload_bytes: int = _MAX_UPLOAD_BYTES,
) -> FastAPI:
    load_dotenv()
    if max_upload_bytes < 1:
        raise ValueError("max_upload_bytes must be positive.")
    storage_dir = storage_dir if storage_dir is not None else Path(
        os.getenv("POLICY_LENS_STORAGE") or "storage"
    )
    policies_dir = storage_dir / "policies"
    store = SQLiteStore(storage_dir / "policy_lens.db")
    provider = _configured_provider(storage_dir) if embedding_provider is None else embedding_provider
    ranker = FlashRankReranker(storage_dir / "flashrank") if reranker is None else reranker
    answer_generator = GeminiAnswerGenerator() if generator is None else generator
    artifact_lock = Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        store.initialize()
        policies_dir.mkdir(parents=True, exist_ok=True)
        yield

    api = FastAPI(title="policy-lens", version="0.2.0", lifespan=lifespan)

    @api.get("/health")
    def health() -> HealthResponse:
        return HealthResponse(
            model_name=answer_generator.model_name,
            indexed_policy_count=store.policy_count(),
            embedding_provider=provider.identifier,
        )

    @api.get("/policies")
    def list_policies() -> list[PolicyRecord]:
        return store.list_policies()

    @api.post("/policies/ingest", status_code=status.HTTP_201_CREATED)
    def ingest_policy(file: Annotated[UploadFile, File()], response: Response) -> PolicyRecord:
        filename = PureWindowsPath(file.filename or "policy.pdf").name or "policy.pdf"
        policy_name = PureWindowsPath(filename).stem.replace("_", " ").strip() or "Policy"
        with TemporaryDirectory(prefix=".upload-", dir=policies_dir) as directory:
            stage = Path(directory)
            upload_path = stage / "upload.pdf"
            _save_pdf(file, upload_path, max_upload_bytes)
            doc_id = pdf_document_id(upload_path)
            destination = policies_dir / doc_id

            with artifact_lock:
                existing = store.get_policy(doc_id)
                if existing is not None:
                    if existing.embedding_provider != provider.identifier or not (
                        (destination / "index.npz").is_file() and (destination / "policy.pdf").is_file()
                    ):
                        raise HTTPException(409, "Delete the existing policy before re-ingesting this PDF.")
                    response.status_code = status.HTTP_200_OK
                    return existing

                chunks, page_count = _parse_pdf(upload_path, policy_name)
                try:
                    index = HybridIndex.build(chunks, provider)
                except (APIError, httpx.TransportError) as error:
                    raise HTTPException(502, "The embedding provider could not index the PDF.") from error
                index_path = index.save(stage)
                upload_path.rename(index_path.parent / "policy.pdf")
                record = PolicyRecord(
                    doc_id=doc_id,
                    policy_name=policy_name,
                    filename=filename,
                    page_count=page_count,
                    chunk_count=len(chunks),
                    table_count=sum(chunk.chunk_type == "table" for chunk in chunks),
                    embedding_provider=provider.identifier,
                    created_at_utc=utc_timestamp(),
                )
                if destination.exists():
                    destination.rename(stage / "unregistered")
                index_path.parent.rename(destination)
                try:
                    store.add_policy(record)
                except Exception:
                    destination.rename(index_path.parent)
                    raise
                return record

    @api.delete("/policies/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_policy(doc_id: Annotated[str, RoutePath(pattern=_DOC_ID_PATTERN)]) -> Response:
        with artifact_lock, TemporaryDirectory(prefix=".delete-", dir=policies_dir) as directory:
            if store.get_policy(doc_id) is None:
                raise HTTPException(404, "Policy not found.")
            destination = policies_dir / doc_id
            staged = Path(directory) / doc_id
            if destination.exists():
                destination.rename(staged)
            try:
                store.delete_policy(doc_id)
            except Exception:
                if staged.exists():
                    staged.rename(destination)
                raise
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @api.post("/query")
    def query(request: QueryRequest, response: Response) -> AuditQueryResponse:
        started = perf_counter()
        with artifact_lock:
            policy = store.get_policy(request.doc_id)
            if policy is None:
                raise HTTPException(404, "Policy not found.")
            try:
                index = HybridIndex.load(policies_dir / request.doc_id)
            except (FileNotFoundError, BadZipFile, ValueError, KeyError, EOFError) as error:
                raise HTTPException(409, "Policy index is unavailable. Delete and re-ingest the PDF.") from error
        if request.retrieval_mode != RetrievalMode.BM25_ONLY and index.embedding_identifier != provider.identifier:
            raise HTTPException(409, "Policy uses another embedding provider. Switch providers or re-ingest.")

        retrieval_started = perf_counter()
        try:
            hits, trace = HybridRetriever(index, provider, ranker).retrieve(
                request.question, request.retrieval_mode, top_k=request.top_k
            )
        except (APIError, httpx.TransportError) as error:
            raise HTTPException(502, "The embedding provider could not embed the question.") from error
        retrieval_elapsed = (perf_counter() - retrieval_started) * 1000
        rerank_ms = trace.stage_latencies_ms.get("rerank", 0.0)

        generation = GenerationResult()
        generation_ms = 0.0
        if hits:
            generation_started = perf_counter()
            try:
                generation = answer_generator.generate(request.question, hits)
            except GeneratorNotConfigured as error:
                raise HTTPException(503, str(error)) from error
            except GenerationFailed as error:
                raise HTTPException(502, str(error)) from error
            generation_ms = (perf_counter() - generation_started) * 1000
        answer = verify_citations(generation.answer, hits)
        report = AuditQueryResponse(
            query_id=uuid4().hex,
            doc_id=policy.doc_id,
            policy_name=policy.policy_name,
            question=request.question,
            retrieval_mode=request.retrieval_mode.value,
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
                model_name=answer_generator.model_name,
            ),
        )
        store.add_query(report)
        response.headers["X-Query-Id"] = report.query_id
        return report

    @api.get("/history")
    def history(limit: Annotated[int, Query(ge=1, le=100)] = 20) -> list[HistoryEntry]:
        return store.list_history(limit)

    @api.delete("/history/{query_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_query(query_id: Annotated[str, RoutePath(pattern=_QUERY_ID_PATTERN)]) -> Response:
        if not store.delete_query(query_id):
            raise HTTPException(404, "Query not found.")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return api


app = create_app()
