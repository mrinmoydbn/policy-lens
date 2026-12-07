import json
from types import SimpleNamespace

import pytest

from policy_lens.qa import GeminiAnswerGenerator, LLMAnswer, verify_citations
from policy_lens.schemas import Citation, PolicyAnswer, PolicyChunk, RetrievedChunk, VerdictType


@pytest.fixture
def evidence():
    text = "A cataract procedure is covered.\nThe limit is INR 40,000 per eye."
    return [RetrievedChunk(chunk=PolicyChunk(
        chunk_id="benefit", doc_id="sample", policy_name="Sample", page_number=8,
        section_title="Benefits", clause_id="4.1", chunk_type="text", text=text, char_count=len(text),
    ))]


def raw_answer(*citations, verdict=VerdictType.CONDITIONALLY_COVERED):
    return PolicyAnswer(
        verdict=verdict,
        answer="Cataract procedures are covered subject to a per-eye limit.",
        key_limits_or_conditions=["INR 40,000 per eye"],
        waiting_period="24 months",
        citations=list(citations),
        abstained=False,
    )


def raw_citation(chunk_id="benefit", quote="the LIMIT   is INR 40,000\nper eye"):
    return Citation(chunk_id=chunk_id, page_number=99, clause_id="9.9", quote=quote, verified=True)


def test_verifier_uses_authoritative_chunk_metadata(evidence) -> None:
    result = verify_citations(raw_answer(raw_citation()), evidence)
    assert result.verdict == VerdictType.CONDITIONALLY_COVERED
    assert not result.abstained
    citation, = result.citations
    assert (citation.chunk_id, citation.page_number, citation.clause_id, citation.verified) == (
        "benefit", 8, "4.1", True,
    )
    assert result.unverified_citations_dropped == 0


def test_verifier_drops_fabricated_ids_and_changed_amounts(evidence) -> None:
    answer = raw_answer(
        raw_citation("invented"),
        raw_citation(quote="The limit is INR 50,000 per eye."),
        raw_citation(quote=" \n "),
        raw_citation(quote="ataract"),
        raw_citation(),
    )
    result = verify_citations(answer, evidence)
    assert len(result.citations) == 1
    assert result.unverified_citations_dropped == 4
    assert not result.abstained


@pytest.mark.parametrize("verdict", [
    VerdictType.COVERED, VerdictType.CONDITIONALLY_COVERED, VerdictType.EXCLUDED,
])
def test_no_verified_evidence_forces_abstention(evidence, verdict) -> None:
    answer = raw_answer(raw_citation(quote="Treatment abroad is included."), verdict=verdict)
    for retrieved in ([], evidence):
        result = verify_citations(answer, retrieved)
        assert result.verdict == "Not Specified"
        assert result.abstained
        assert "does not verify" in result.answer
        assert not result.citations
        assert result.unverified_citations_dropped == 1
        assert result.key_limits_or_conditions == []
        assert result.waiting_period is None


@pytest.mark.parametrize("use_parsed", [True, False])
def test_gemini_structured_output_and_token_cost_offline(evidence, monkeypatch, use_parsed) -> None:
    from google import genai

    calls = []
    answer = LLMAnswer(
        verdict=VerdictType.COVERED,
        answer="Cataract procedures are covered.",
        key_limits_or_conditions=[],
        waiting_period=None,
        citations=[{"chunk_id": "benefit", "quote": "A cataract procedure is covered."}],
        abstained=False,
    )

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            parsed=answer if use_parsed else None,
            text=None if use_parsed else answer.model_dump_json(),
            usage_metadata=SimpleNamespace(
                prompt_token_count=100, candidates_token_count=40, thoughts_token_count=10,
            ),
        )

    monkeypatch.setattr(genai, "Client", lambda **_: SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    ))
    generator = GeminiAnswerGenerator(api_key="unused", model="test", pricing={"test": (0.5, 2.0)})
    assert generator.generate("No evidence?", []).answer is None
    assert not calls
    result = generator.generate("Is cataract covered?", evidence)
    invocation, = calls
    assert invocation["config"]["response_schema"] is LLMAnswer
    assert invocation["config"]["response_mime_type"] == "application/json"
    assert json.loads(invocation["contents"]) == {
        "question": "Is cataract covered?",
        "evidence": [f"[benefit | page 8 | clause 4.1]\n{evidence[0].chunk.text}"],
    }
    assert result.answer == answer
    assert (result.prompt_tokens, result.output_tokens, result.estimated_cost_usd) == (100, 50, 0.00015)
