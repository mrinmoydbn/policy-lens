import json
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from policy_lens import ui
from policy_lens.schemas import (
    AuditQueryResponse, Citation, PolicyAnswer, PolicyChunk, QueryTelemetry, RetrievedChunk,
    RetrievalDebugTrace, VerdictType,
)
from policy_lens.storage import HistoryEntry, PolicyRecord


@pytest.fixture
def report():
    quote = "Cataract treatment is covered up to INR 40,000 per eye."
    text = f"| Service | Limit |\n| Cataract | INR 40,000 |\n{quote}"
    chunk = PolicyChunk(
        chunk_id="cataract", doc_id="1" * 24, policy_name="Sample Policy", page_number=2,
        section_title="Sub-limits", clause_id="4.1", chunk_type="table", text=text, char_count=len(text),
    )
    hit = RetrievedChunk(
        chunk=chunk, bm25_score=0.0, vector_score=0.75, rrf_score=0.032,
        rerank_score=0.91, retrieval_sources=["bm25", "vector"],
    )
    candidate = RetrievedChunk(
        chunk=chunk.model_copy(update={"chunk_id": "other"}), vector_score=0.8, retrieval_sources=["vector"],
    )
    return AuditQueryResponse(
        query_id="2" * 32, doc_id=chunk.doc_id, policy_name=chunk.policy_name,
        question=ui.SAMPLE_QUESTIONS["Cataract limits"], retrieval_mode="hybrid_rerank",
        answer=PolicyAnswer(
            verdict=VerdictType.CONDITIONALLY_COVERED, answer=quote, key_limits_or_conditions=["INR 40,000 per eye"],
            waiting_period="Two years", abstained=False, unverified_citations_dropped=1,
            citations=[Citation(chunk_id=chunk.chunk_id, page_number=2, clause_id="4.1", quote=quote, verified=True)],
        ),
        retrieved_chunks=[hit],
        debug_trace=RetrievalDebugTrace(
            bm25_top_k=[hit], vector_top_k=[candidate, hit], fused_top_k=[hit], reranked_top_k=[hit],
        ),
        telemetry=QueryTelemetry(
            model_name="offline", retrieval_ms=2, rerank_ms=1, generation_ms=3, total_ms=7,
            prompt_tokens=100, output_tokens=25, estimated_cost_usd=0.00012,
        ),
    )


def test_evidence_and_retrieval_formatting(report):
    verified, = report.answer.citations
    unverified = verified.model_copy(update={"verified": False})
    missing_chunk = verified.model_copy(update={"chunk_id": "missing"})
    citations = report.answer.model_copy(update={"citations": [verified, unverified, missing_chunk]})
    assert ui.verified_evidence(report.model_copy(update={"answer": citations})) == [
        (verified, report.retrieved_chunks[0].chunk),
    ]
    assert ui.citation_label(verified) == "Page 2 · Clause 4.1"
    assert ui.citation_label(verified.model_copy(update={"clause_id": None})) == "Page 2 · No clause ID"

    row, = ui.retrieval_rows(report)
    assert row["BM25 score"] == 0.0
    assert row["Vector score"] == 0.75
    assert row["RRF score"] == 0.032
    assert row["Rerank score"] == 0.91
    assert row["Sources"] == "bm25, vector"
    assert (row["Final rank"], row["Vector rank"], row["Rerank rank"]) == (1, 2, 1)
    final, candidate = ui.retrieval_rows(report, include_candidates=True)
    assert final == row
    assert candidate["Chunk ID"] == "other" and candidate["Vector rank"] == 1
    assert candidate["Final rank"] is None and candidate["Rerank score"] is None


def test_streamlit_initializes_and_runs_audit_offline(monkeypatch, report):
    policy = PolicyRecord(
        doc_id=report.doc_id, policy_name=report.policy_name, filename="sample.pdf", page_count=2,
        chunk_count=3, table_count=1, embedding_provider="hashing", created_at_utc="2026-01-01T10:30:45+00:00",
    )
    history = HistoryEntry(
        query_id=report.query_id, doc_id=report.doc_id, policy_name=report.policy_name,
        question=report.question, retrieval_mode=report.retrieval_mode, verdict=report.answer.verdict,
        abstained=False, total_ms=7, prompt_tokens=100, output_tokens=25, estimated_cost_usd=0.00012,
        created_at_utc=policy.created_at_utc, response=report,
    )
    submitted = []
    policies = [policy.model_dump(mode="json")]

    def handle_request(self, request):
        match request.method, request.url.path:
            case "GET", "/health":
                return httpx.Response(200, json={"status": "ok"})
            case "GET", "/policies":
                return httpx.Response(200, json=policies)
            case "DELETE", path if path == f"/policies/{policy.doc_id}":
                policies.clear()
                return httpx.Response(204)
            case "GET", "/history":
                assert request.url.params["limit"] == "20"
                return httpx.Response(200, json=[history.model_dump(mode="json")] if submitted else [])
            case "POST", "/query":
                submitted.append(json.loads(request.content))
                return httpx.Response(200, json=report.model_dump(mode="json"))
            case _:
                pytest.fail(f"Unexpected API request {request.method} {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    app = AppTest.from_file(Path(ui.__file__), default_timeout=20).run()
    assert not app.exception and not app.error
    assert app.title[0].value == "Policy Lens"
    assert [tab.label for tab in app.tabs] == ["Retrieval Breakdown", "Query Telemetry & History"]
    assert app.sidebar.selectbox(key="policy_id").value == policy.doc_id
    assert app.sidebar.number_input[0].value == 5

    next(button for button in app.button if button.label == "Cataract limits").click().run()
    assert app.text_input(key="audit_question").value == report.question
    next(button for button in app.button if button.label == "Run audit").click().run()
    assert not app.exception and not app.error
    assert submitted == [{
        "doc_id": policy.doc_id, "question": report.question, "retrieval_mode": "hybrid_rerank", "top_k": 5,
    }]
    assert any(element.value == "Page 2 · Clause 4.1" for element in app.text)
    assert any("dropped 1 unverified citation" in element.value for element in app.caption)
    assert any(metric.label == "Estimated cost (USD)" and metric.value == "$0.000120" for metric in app.metric)
    assert len(app.dataframe) == 2
    assert app.dataframe[1].value.iloc[0]["Mode"] == "Hybrid + Rerank"

    app.sidebar.checkbox(key=f"confirm_{policy.doc_id}").check().run()
    next(button for button in app.sidebar.button if button.label == "Delete selected policy").click().run()
    assert not app.exception and not app.error
    assert not policies
    assert all(widget.label != "Active policy" for widget in app.sidebar.selectbox)
    assert len(app.dataframe) == 2

    state = app.session_state
    state["history_table"] = {"selection": {"rows": [0]}}
    state["audit_report"] = None
    monkeypatch.setattr(ui.st, "session_state", state)
    ui.open_history_selection([history])
    assert state["audit_report"] == report
    assert len(submitted) == 1


def test_ingest_error_preserves_api_detail():
    def reject(request):
        return httpx.Response(422, json={"detail": "PDF lacks searchable policy text."})

    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reject)) as client:
        with pytest.raises(ui.PolicyAPIError, match="PDF lacks searchable policy text"):
            ui.read_api(client, "POST", "/policies/ingest", ui.POLICY)
