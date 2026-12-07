"""Streamlit workspace for the local policy-lens API."""

import os
from datetime import datetime
from typing import TypeVar

import httpx
import streamlit as st
from pydantic import TypeAdapter, ValidationError

from policy_lens.retrieval import RetrievalMode
from policy_lens.schemas import AuditQueryResponse, Citation, PolicyChunk, QueryTelemetry, VerdictType
from policy_lens.storage import HistoryEntry, PolicyRecord


MODE_LABELS = {
    RetrievalMode.HYBRID_RERANK: "Hybrid + Rerank",
    RetrievalMode.HYBRID_RRF: "Hybrid RRF",
    RetrievalMode.VECTOR_ONLY: "Vector only",
    RetrievalMode.BM25_ONLY: "BM25 only",
}
VERDICT_COLORS = {
    VerdictType.COVERED: "green",
    VerdictType.CONDITIONALLY_COVERED: "orange",
    VerdictType.EXCLUDED: "red",
    VerdictType.NOT_SPECIFIED: "gray",
}
SAMPLE_QUESTIONS = {
    "Room rent and ICU": "What room rent and ICU caps apply, and is there a proportionate deduction?",
    "Cataract limits": "What is the cataract sub-limit per eye or policy year?",
    "Waiting periods": "What waiting periods apply to pre-existing diseases and named conditions?",
    "Exclusions": "Which treatments are permanently excluded from coverage?",
}
POLICIES = TypeAdapter(list[PolicyRecord])
POLICY = TypeAdapter(PolicyRecord)
AUDIT = TypeAdapter(AuditQueryResponse)
HISTORY = TypeAdapter(list[HistoryEntry])
AUDIT_TIMEOUT = httpx.Timeout(300.0, connect=5.0)
MAX_PDF_BYTES = 20 * 1024 * 1024
T = TypeVar("T")


class PolicyAPIError(Exception):
    """An API error safe to display in the workspace."""


def api_request(client: httpx.Client, method: str, path: str, **kwargs) -> httpx.Response:
    try:
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
    except httpx.TimeoutException as error:
        raise PolicyAPIError("The API request timed out. Check FastAPI before retrying.") from error
    except httpx.RequestError as error:
        raise PolicyAPIError("Could not reach FastAPI. Check that it is running and verify the API address.") from error
    except httpx.HTTPStatusError as error:
        try:
            body = error.response.json()
        except ValueError:
            body = None
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, str):
            raise PolicyAPIError(detail) from error
        raise PolicyAPIError(f"The API returned HTTP {error.response.status_code}.") from error
    return response


def read_api(client: httpx.Client, method: str, path: str, schema: TypeAdapter[T], **kwargs) -> T:
    response = api_request(client, method, path, **kwargs)
    try:
        return schema.validate_json(response.content)
    except ValidationError as error:
        raise PolicyAPIError("The API returned an unexpected response. Check that FastAPI is up to date.") from error


def citation_label(citation: Citation) -> str:
    clause = f"Clause {citation.clause_id}" if citation.clause_id else "No clause ID"
    return f"Page {citation.page_number} · {clause}"


def verified_evidence(report: AuditQueryResponse) -> list[tuple[Citation, PolicyChunk]]:
    chunks = {hit.chunk.chunk_id: hit.chunk for hit in report.retrieved_chunks}
    return [
        (citation, chunks[citation.chunk_id])
        for citation in report.answer.citations
        if citation.verified and citation.chunk_id in chunks
    ]


def retrieval_rows(
    report: AuditQueryResponse, *, include_candidates: bool = False
) -> list[dict[str, str | int | float | None]]:
    trace = report.debug_trace
    stages = {
        "BM25": trace.bm25_top_k,
        "Vector": trace.vector_top_k,
        "RRF": trace.fused_top_k,
        "Rerank": trace.reranked_top_k,
    }
    positions = {
        name: {hit.chunk.chunk_id: rank for rank, hit in enumerate(hits, start=1)}
        for name, hits in stages.items()
    }
    final = {hit.chunk.chunk_id: hit for hit in report.retrieved_chunks}
    final_ranks = {chunk_id: rank for rank, chunk_id in enumerate(final, start=1)}
    displayed = final.copy()
    if include_candidates:
        for hits in reversed(stages.values()):
            for hit in hits:
                displayed.setdefault(hit.chunk.chunk_id, hit)

    return [
        {
            "Final rank": final_ranks.get(chunk_id),
            "Page": hit.chunk.page_number,
            "Clause": hit.chunk.clause_id,
            "BM25 score": hit.bm25_score,
            "Vector score": hit.vector_score,
            "RRF score": hit.rrf_score,
            "Rerank score": hit.rerank_score,
            "Sources": ", ".join(hit.retrieval_sources),
            **{f"{name} rank": ranks.get(chunk_id) for name, ranks in positions.items()},
            "Section": hit.chunk.section_title,
            "Chunk ID": chunk_id,
        }
        for chunk_id, hit in displayed.items()
    ]


def history_rows(entries: list[HistoryEntry]) -> list[dict[str, str | float]]:
    return [
        {
            "Question": entry.question,
            "Policy": entry.policy_name,
            "Verdict": entry.verdict.value,
            "Mode": MODE_LABELS.get(entry.retrieval_mode, entry.retrieval_mode),
            "Total (ms)": entry.total_ms,
            "Run at (UTC)": datetime.fromisoformat(entry.created_at_utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
        for entry in entries
    ]


def render_sidebar(client: httpx.Client) -> tuple[PolicyRecord | None, RetrievalMode, int]:
    active = None
    with st.sidebar:
        st.header("Policies")
        pdf = st.file_uploader("Upload a searchable PDF", type="pdf", help="Maximum file size is 20 MiB.")
        if st.button("Index PDF", disabled=pdf is None) and pdf is not None:
            if pdf.size > MAX_PDF_BYTES:
                st.error("PDF exceeds the 20 MiB upload size limit.")
            else:
                try:
                    with st.spinner("Uploading and indexing the PDF…", show_time=True):
                        indexed = read_api(
                            client, "POST", "/policies/ingest", POLICY, timeout=AUDIT_TIMEOUT,
                            files={"file": (pdf.name, pdf.getvalue(), "application/pdf")},
                        )
                except PolicyAPIError as error:
                    st.error(str(error))
                else:
                    st.session_state.policy_id = indexed.doc_id
                    st.session_state.policy_notice = f"Indexed {indexed.policy_name}."
                    st.rerun()

        try:
            records = read_api(client, "GET", "/policies", POLICIES)
        except PolicyAPIError as error:
            st.error(str(error))
        else:
            policies = {record.doc_id: record for record in records}
            if st.session_state.get("policy_id") not in policies:
                st.session_state.pop("policy_id", None)
            if policies:
                active_id = st.selectbox(
                    "Active policy", list(policies), key="policy_id",
                    format_func=lambda doc_id: f"{policies[doc_id].policy_name} · {doc_id[:8]}",
                )
                active = policies[active_id]
                st.text(active.filename)
                st.caption(f"Pages {active.page_count} · Chunks {active.chunk_count} · Tables {active.table_count}")

                with st.expander("Delete policy"):
                    st.caption("Removes the PDF and index. Saved audits stay in history.")
                    confirmed = st.checkbox("Confirm deletion", key=f"confirm_{active_id}")
                    if st.button("Delete selected policy", disabled=not confirmed):
                        try:
                            api_request(client, "DELETE", f"/policies/{active_id}")
                        except PolicyAPIError as error:
                            st.error(str(error))
                        else:
                            st.session_state.policy_notice = f"Deleted {active.policy_name}."
                            st.rerun()
            else:
                st.caption("No policies indexed yet.")

        st.divider()
        st.header("Retrieval settings")
        mode = st.selectbox("Retrieval mode", list(MODE_LABELS), format_func=MODE_LABELS.__getitem__)
        top_k = st.number_input("Top results", min_value=1, max_value=20, value=5)
    return active, mode, top_k


def render_result(report: AuditQueryResponse) -> None:
    answer = report.answer
    mode = MODE_LABELS.get(report.retrieval_mode, report.retrieval_mode)
    st.divider()
    st.subheader("Audit result")
    st.text(f"{report.policy_name} · {mode}")
    st.text(report.question)
    verdict, citations = st.columns([1, 1.25], gap="large")
    with verdict, st.container(border=True):
        st.badge(answer.verdict.value, color=VERDICT_COLORS[answer.verdict])
        if answer.abstained:
            st.warning("The audit abstained from a coverage determination.")
        st.text(answer.answer)
        if answer.key_limits_or_conditions:
            st.markdown("**Limits and conditions**")
            for condition in answer.key_limits_or_conditions:
                st.text(f"• {condition}")
        st.markdown("**Waiting period**")
        st.text(answer.waiting_period or "Not specified in the audit.")

    with citations:
        st.markdown("**Verified citations**")
        if answer.unverified_citations_dropped:
            count = answer.unverified_citations_dropped
            noun = "citation" if count == 1 else "citations"
            st.caption(f"Verifier dropped {count} unverified {noun}.")
        evidence = verified_evidence(report)
        if not evidence:
            st.caption("No verified citations for this audit.")
        for citation, chunk in evidence:
            with st.container(border=True):
                st.text(citation_label(citation))
                st.badge(chunk.chunk_type, color="violet" if chunk.chunk_type == "table" else "blue")
                st.text(citation.quote)
                with st.expander("Full surrounding chunk"):
                    st.text(chunk.text)


def render_retrieval(report: AuditQueryResponse | None) -> None:
    if report is None:
        st.info("Run an audit or open a saved report to inspect retrieval.")
        return
    include_candidates = st.checkbox("Include candidates outside the final results")
    rows = retrieval_rows(report, include_candidates=include_candidates)
    if not rows:
        st.caption("This query retrieved no chunks.")
        return
    st.caption("Ranks start at 1. Empty cells indicate a chunk has no score or rank for that stage.")
    st.dataframe(
        rows, hide_index=True,
        column_config={
            f"{stage} score": st.column_config.NumberColumn(format="%.4f")
            for stage in ("BM25", "Vector", "RRF", "Rerank")
        },
    )


def render_telemetry(telemetry: QueryTelemetry) -> None:
    st.text(f"Model · {telemetry.model_name}")
    latencies = {
        "Retrieval": telemetry.retrieval_ms,
        "Rerank": telemetry.rerank_ms,
        "Generation": telemetry.generation_ms,
        "Total latency": telemetry.total_ms,
    }
    for column, (label, value) in zip(st.columns(4), latencies.items(), strict=True):
        column.metric(label, f"{value:,.1f} ms")
    prompt, output, cost = st.columns(3)
    prompt.metric("Prompt tokens", f"{telemetry.prompt_tokens:,}")
    output.metric("Output tokens", f"{telemetry.output_tokens:,}")
    cost.metric("Estimated cost (USD)", f"${telemetry.estimated_cost_usd:,.6f}")


def open_history_selection(entries: list[HistoryEntry]) -> None:
    rows = st.session_state.history_table["selection"]["rows"]
    if rows and 0 <= rows[0] < len(entries):
        st.session_state.audit_report = entries[rows[0]].response


def render_history(client: httpx.Client) -> None:
    st.markdown("**Recent audits**")
    try:
        entries = read_api(client, "GET", "/history", HISTORY, params={"limit": 20})
    except PolicyAPIError as error:
        st.error(str(error))
        return
    if not entries:
        st.caption("No saved audits yet.")
        return
    st.caption("Select a row to reopen its saved audit above.")
    st.dataframe(
        history_rows(entries), hide_index=True, key="history_table", selection_mode="single-row",
        on_select=lambda: open_history_selection(entries),
        column_config={"Total (ms)": st.column_config.NumberColumn(format="%.1f")},
    )


def set_sample_question(question: str) -> None:
    st.session_state.audit_question = question


def main() -> None:
    st.set_page_config(page_title="Policy Lens", layout="wide")
    st.title("Policy Lens")
    st.caption("Audit health policy fine print and inspect the clauses behind each verdict.")
    if notice := st.session_state.pop("policy_notice", None):
        st.toast(notice)

    api_url = os.getenv("POLICY_LENS_API_URL") or "http://127.0.0.1:8000"
    with httpx.Client(base_url=api_url, timeout=httpx.Timeout(10.0, connect=5.0)) as client:
        active, mode, top_k = render_sidebar(client)
        question = st.text_input("Policy question", key="audit_question", max_chars=2000).strip()
        for column, (label, sample) in zip(st.columns(4), SAMPLE_QUESTIONS.items(), strict=True):
            column.button(label, on_click=set_sample_question, args=(sample,))

        if active is None:
            st.caption("Select an indexed policy in the sidebar to run a new audit.")
        run_audit = st.button("Run audit", type="primary", disabled=active is None or not question)
        if run_audit and active is not None and question:
            try:
                with st.spinner("Retrieving clauses and verifying the answer…", show_time=True):
                    report = read_api(client, "POST", "/query", AUDIT, timeout=AUDIT_TIMEOUT, json={
                        "doc_id": active.doc_id, "question": question, "retrieval_mode": mode.value, "top_k": top_k,
                    })
            except PolicyAPIError as error:
                st.error(str(error))
            else:
                st.session_state.audit_report = report
                st.session_state.pop("history_table", None)

        report = st.session_state.get("audit_report")
        if report is not None:
            render_result(report)

        breakdown, telemetry = st.tabs(["Retrieval Breakdown", "Query Telemetry & History"])
        with breakdown:
            render_retrieval(report)
        with telemetry:
            if report is not None:
                render_telemetry(report.telemetry)
                st.divider()
            render_history(client)


if __name__ == "__main__":
    main()
