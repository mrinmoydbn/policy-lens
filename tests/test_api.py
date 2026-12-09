import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen.canvas import Canvas

from policy_lens import api
from policy_lens.embeddings import FastEmbedProvider, HashingEmbeddingProvider
from policy_lens.qa import MockAnswerGenerator
from policy_lens.retrieval import FlashRankReranker, RetrievalMode


class MockReranker:
    def score(self, question, hits):
        return {hit.chunk.chunk_id: 0.5 for hit in hits}


@pytest.fixture
def pdf_bytes():
    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=(600, 800), invariant=True)
    pdf.drawString(40, 650, "4.1 Cataract treatment is covered up to INR 40,000 per eye.")
    pdf.showPage()
    pdf.drawString(40, 650, "5.2 Dental treatment excludes routine cleaning.")
    pdf.save()
    return buffer.getvalue()


@pytest.fixture
def test_app(tmp_path):
    return api.create_app(
        storage_dir=tmp_path,
        embedding_provider=HashingEmbeddingProvider(),
        reranker=MockReranker(),
        generator=MockAnswerGenerator(),
    )


def upload(client, pdf, filename="Sample_Policy.pdf"):
    return client.post("/policies/ingest", files={"file": (filename, pdf, "application/pdf")})


def test_policy_and_query_lifecycle(test_app, tmp_path, pdf_bytes) -> None:
    with TestClient(test_app) as client:
        assert client.get("/health").json() == {
            "status": "ok", "model_name": "mock", "indexed_policy_count": 0,
            "embedding_provider": HashingEmbeddingProvider().identifier,
        }
        assert client.get("/policies").json() == []
        uploaded = upload(client, pdf_bytes, r"C:\fakepath\Sample_Policy.pdf")
        assert uploaded.status_code == 201, uploaded.text
        policy = uploaded.json()
        doc_id = policy["doc_id"]
        artifacts = tmp_path / "policies" / doc_id
        assert (artifacts / "policy.pdf").read_bytes() == pdf_bytes
        assert (artifacts / "index.npz").is_file()
        assert policy["filename"] == "Sample_Policy.pdf"
        assert (policy["policy_name"], policy["page_count"], policy["chunk_count"], policy["table_count"]) == (
            "Sample Policy", 2, 2, 0,
        )
        duplicate = upload(client, pdf_bytes)
        assert duplicate.status_code == 200 and duplicate.json() == policy
        assert client.get("/health").json()["indexed_policy_count"] == 1
        assert client.get("/policies").json() == [policy]

        query_ids = []
        for mode in RetrievalMode:
            response = client.post("/query", json={
                "doc_id": doc_id, "question": "cataract limit", "retrieval_mode": mode.value, "top_k": 1,
            })
            assert response.status_code == 200, response.text
            report = response.json()
            assert report["query_id"] == response.headers["X-Query-Id"]
            assert report["retrieval_mode"] == mode.value
            assert len(report["retrieved_chunks"]) == 1
            citation, = report["answer"]["citations"]
            assert (citation["verified"], citation["page_number"], citation["clause_id"]) == (True, 1, "4.1")
            telemetry = report["telemetry"]
            assert telemetry["model_name"] == "mock" and telemetry["estimated_cost_usd"] == 0
            assert telemetry["total_ms"] >= telemetry["generation_ms"] >= 0
            assert ("rerank" in report["debug_trace"]["stage_latencies_ms"]) == (
                mode == RetrievalMode.HYBRID_RERANK
            )
            query_ids.append(report["query_id"])

        latest, = client.get("/history?limit=1").json()
        assert latest["response"] == report
        assert latest["query_id"] == query_ids[-1]
        assert len(client.get("/history").json()) == 4
        assert client.delete(f"/history/{query_ids[0]}").status_code == 204
        assert client.delete(f"/history/{query_ids[0]}").status_code == 404
        assert client.delete(f"/policies/{doc_id}").status_code == 204
        assert not artifacts.exists()
        assert client.get("/policies").json() == []
        assert client.delete(f"/policies/{doc_id}").status_code == 404
        assert client.post("/query", json={"doc_id": doc_id, "question": "cataract"}).status_code == 404
        assert len(client.get("/history").json()) == 3

    with TestClient(test_app) as restarted:
        assert restarted.get("/history?limit=1").json() == [latest]


def test_validates_pdf_size_format_and_query_input(test_app, tmp_path, pdf_bytes) -> None:
    with TestClient(test_app) as client:
        assert client.post("/policies/ingest").status_code == 422
        assert upload(client, b"not a PDF").status_code == 415
        assert upload(client, b"%PDF-1.7\ninvalid").status_code == 422
        assert client.get("/history?limit=0").status_code == 422
        assert client.get("/policies").json() == []
        assert list((tmp_path / "policies").iterdir()) == []
        for overrides in (
            {"question": "   "}, {"top_k": "5"}, {"top_k": 21}, {"retrieval_mode": "invalid"},
            {"doc_id": "../anything"},
        ):
            request = {"doc_id": "0" * 24, "question": "cataract", **overrides}
            assert client.post("/query", json=request).status_code == 422

    app = api.create_app(
        storage_dir=tmp_path, max_upload_bytes=len(pdf_bytes) - 1,
        embedding_provider=HashingEmbeddingProvider(), generator=MockAnswerGenerator(),
    )
    with TestClient(app) as client:
        assert upload(client, pdf_bytes).status_code == 413
        assert client.get("/policies").json() == []


def test_default_ingest_uses_fastembed_and_reranks_with_flashrank(tmp_path, pdf_bytes, monkeypatch) -> None:
    from google import genai

    def generate_content(*, contents, **_):
        calls.append("generate_content")
        label, quote = json.loads(contents)["evidence"][0].split("\n", 1)
        return SimpleNamespace(parsed=None, usage_metadata=None, text=json.dumps({
            "verdict": "Covered",
            "answer": "The retrieved excerpt describes cataract coverage.",
            "key_limits_or_conditions": [],
            "waiting_period": None,
            "citations": [{"chunk_id": label[1:].split(" | ", 1)[0], "quote": quote}],
            "abstained": False,
        }))

    def gemini_client(**_):
        calls.append("gemini_client")
        return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

    def local_documents(self, texts):
        calls.append("embed_documents")
        return hashing.embed_documents(texts)

    def local_rerank(self, question, candidates):
        calls.append("flashrank")
        return MockReranker().score(question, candidates)

    calls = []
    hashing = HashingEmbeddingProvider()
    monkeypatch.setattr(api, "load_dotenv", lambda: None)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("FASTEMBED_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-key")
    monkeypatch.setattr(genai, "Client", gemini_client)
    monkeypatch.setattr(FastEmbedProvider, "embed_documents", local_documents)
    monkeypatch.setattr(FastEmbedProvider, "embed_query", lambda self, query: hashing.embed_query(query))
    monkeypatch.setattr(FlashRankReranker, "score", local_rerank)
    with TestClient(api.create_app(storage_dir=tmp_path)) as client:
        assert client.get("/health").json()["embedding_provider"] == "fastembed:BAAI/bge-small-en-v1.5"
        result = upload(client, pdf_bytes)
        assert result.status_code == 201, result.text
        assert calls == ["embed_documents"]

        response = client.post("/query", json={
            "doc_id": result.json()["doc_id"], "question": "cataract", "top_k": 1,
        })
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["retrieval_mode"] == "hybrid_rerank"
        assert report["answer"]["citations"][0]["verified"]
        assert calls == ["embed_documents", "flashrank", "gemini_client", "generate_content"]


def test_dotenv_can_explicitly_enable_gemini_embeddings(tmp_path, pdf_bytes, monkeypatch) -> None:
    from dotenv import load_dotenv
    from google import genai

    def embed_content(*, contents, config, **_):
        calls.append(config["task_type"])
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0]) for _ in contents])

    env_file = tmp_path / ".env"
    env_file.write_text(
        "EMBEDDING_PROVIDER=gemini\nGEMINI_API_KEY=offline-test-key\nGEMINI_EMBEDDING_MODEL=test-model\n",
        encoding="utf-8",
    )
    calls = []
    for variable in ("EMBEDDING_PROVIDER", "GEMINI_API_KEY", "GEMINI_EMBEDDING_MODEL"):
        monkeypatch.setenv(variable, "")
    monkeypatch.setattr(api, "load_dotenv", lambda: load_dotenv(env_file, override=True))
    monkeypatch.setattr(genai, "Client", lambda **_: SimpleNamespace(
        models=SimpleNamespace(embed_content=embed_content)
    ))
    with TestClient(api.create_app(storage_dir=tmp_path)) as client:
        assert client.get("/health").json()["embedding_provider"] == "gemini:test-model"
        result = upload(client, pdf_bytes)
        assert result.status_code == 201, result.text
        assert result.json()["embedding_provider"] == "gemini:test-model"
        assert calls == ["RETRIEVAL_DOCUMENT"]


def test_query_without_evidence_skips_generation(tmp_path, pdf_bytes) -> None:
    class NeverGenerate(MockAnswerGenerator):
        def generate(self, question, hits):
            pytest.fail("Generator should not be called without evidence")

    app = api.create_app(
        storage_dir=tmp_path, embedding_provider=HashingEmbeddingProvider(), generator=NeverGenerate(),
    )
    with TestClient(app) as client:
        policy = upload(client, pdf_bytes).json()
        query = client.post("/query", json={
            "doc_id": policy["doc_id"], "question": "astronomy", "retrieval_mode": "bm25_only",
        })
        assert query.status_code == 200, query.text
        body = query.json()
        assert body["answer"]["verdict"] == "Not Specified"
        assert body["answer"]["abstained"] and body["retrieved_chunks"] == []
        assert body["telemetry"]["generation_ms"] == 0.0


def test_bundled_workspace_seeds_policies_and_uses_request_key_once(tmp_path, pdf_bytes, monkeypatch) -> None:
    from google import genai

    source = tmp_path / "Bundled_Policy.pdf"
    source.write_bytes(pdf_bytes)
    keys = []

    def generate_content(*, contents, **_):
        label, quote = json.loads(contents)["evidence"][0].split("\n", 1)
        return SimpleNamespace(parsed=None, usage_metadata=None, text=json.dumps({
            "verdict": "Covered",
            "answer": "The excerpt describes cataract coverage.",
            "key_limits_or_conditions": [],
            "waiting_period": None,
            "citations": [{"chunk_id": label[1:].split(" | ", 1)[0], "quote": quote}],
            "abstained": False,
        }))

    def gemini_client(*, api_key, **_):
        keys.append(api_key)
        return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

    monkeypatch.setattr(api, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(genai, "Client", gemini_client)
    app = api.create_app(
        storage_dir=tmp_path / "workspace", embedding_provider=HashingEmbeddingProvider(),
        reranker=MockReranker(), bundled_policies=(source,),
    )
    with TestClient(app) as client:
        response = client.get("/policies")
        assert response.headers["X-Policy-Lens-Workspace"] == "bundled"
        policy, = response.json()
        assert policy["filename"] == source.name
        assert upload(client, pdf_bytes).status_code == 403
        assert client.delete(f"/policies/{policy['doc_id']}").status_code == 403
        request = {"doc_id": policy["doc_id"], "question": "cataract", "retrieval_mode": "bm25_only"}

        live = client.post("/query", json=request, headers={"X-Gemini-API-Key": "request-only-test-key"})
        assert live.status_code == 200, live.text
        assert live.json()["answer"]["citations"][0]["verified"]
        assert client.post("/query", json=request).status_code == 503
        assert keys == ["request-only-test-key"]
        assert client.get("/history").json() == []

    with TestClient(app) as restarted:
        assert restarted.get("/policies").json() == [policy]
