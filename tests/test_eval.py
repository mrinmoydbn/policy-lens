from pathlib import Path

import pytest
from google.genai.errors import APIError
from pydantic import ValidationError

from policy_lens.evaluation import CATEGORIES, EvalQuestion, QARun, load_questions, score_qa, score_retrieval
from policy_lens.qa import GenerationFailed, GenerationResult
from policy_lens.schemas import Citation, PolicyAnswer, PolicyChunk, RetrievedChunk, VerdictType


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def questions():
    return load_questions(ROOT / "eval" / "questions.json")


def test_dataset_schema(questions):
    assert len(questions) == len({question.id for question in questions}) == 30
    assert sum(question.should_abstain for question in questions) == 5
    assert {question.category for question in questions} == set(CATEGORIES)
    assert {q.pdf_filename for q in questions} == {p.name for p in (ROOT / "data" / "policies").glob("*.pdf")}
    for question in questions:
        assert question.should_abstain == (question.expected_verdict == VerdictType.NOT_SPECIFIED)
        assert bool(question.evidence_targets) != question.should_abstain
    with pytest.raises(ValidationError, match="Expected pages must match"):
        EvalQuestion.model_validate({**questions[0].model_dump(), "expected_pages": [999]})
    with pytest.raises(ValidationError):
        EvalQuestion.model_validate({**questions[0].model_dump(), "expected_pages": ["9"]})


def make_hit(page, clause, text):
    return RetrievedChunk(chunk=PolicyChunk(
        chunk_id=f"{page}-{clause}-{text}", doc_id="doc", policy_name="Policy",
        page_number=page, clause_id=clause, chunk_type="text",
        section_title="Coverage", char_count=len(text), text=text,
    ))


def test_hit_recall_mrr_use_rank_and_distinct_evidence(questions):
    question = next(q for q in questions if q.id == "nm-07")
    room, icu, cataract = question.evidence_targets
    table = make_hit(room.page, room.clause, f"{room.anchor}\n{icu.anchor}")
    wrong_clause = make_hit(room.page, "3.2", room.anchor)
    wrong_page = make_hit(room.page + 1, room.clause, room.anchor)
    wrong_text = make_hit(room.page, room.clause, "A same-page distractor.")
    base_cataract = make_hit(cataract.page, cataract.clause, cataract.anchor.upper())
    hits = [wrong_clause, wrong_page, wrong_text, table, table, base_cataract]

    score = score_retrieval(question, hits)
    assert (score.hit, score.recall, score.reciprocal_rank) == (1.0, 2 / 3, 1 / 4)
    assert score.missing == (cataract,)
    assert score_retrieval(question, hits, k=6).recall == 1
    missed = score_retrieval(question, hits, k=3)
    assert (missed.hit, missed.recall, missed.reciprocal_rank) == (0.0, 0.0, 0.0)
    assert score_retrieval(next(q for q in questions if q.should_abstain), hits) is None
    with pytest.raises(ValueError, match="at least 1"):
        score_retrieval(question, hits, k=0)


def test_qa_metric_denominators(questions):
    grounded = next(q for q in questions if q.expected_verdict == VerdictType.CONDITIONALLY_COVERED)
    unanswerable = next(q for q in questions if q.should_abstain)
    citation = Citation(chunk_id="a", page_number=1, clause_id=None, quote="A quote.", verified=True)
    right = PolicyAnswer(
        verdict=grounded.expected_verdict, answer="Conditionally covered", key_limits_or_conditions=[],
        waiting_period=None, citations=[citation], abstained=False, unverified_citations_dropped=2,
    )
    wrong_verdict = right.model_copy(update={
        "verdict": VerdictType.COVERED, "unverified_citations_dropped": 0,
    })
    abstained = right.model_copy(update={
        "verdict": VerdictType.NOT_SPECIFIED, "abstained": True, "citations": [],
        "unverified_citations_dropped": 0,
    })
    runs = [
        QARun(grounded, right, 10, 0.002), QARun(grounded, wrong_verdict, 20, 0.004),
        QARun(unanswerable, abstained, 30, 0),
    ]
    result = score_qa(runs)
    assert result.verdict_accuracy == pytest.approx(2 / 3)
    assert result.abstention_accuracy == 1.0
    assert result.citation_verification_rate == 0.5 and result.dropped_citations == 2
    assert result.average_latency_ms == 20
    assert result.cost_per_thousand_usd == pytest.approx(2)
    assert score_qa(runs[-1:]).citation_verification_rate is None
    assert score_qa([QARun(grounded, abstained, 1, 0)]).abstention_accuracy == 0


def test_rate_limit_retries_honor_gemini_delay(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from eval import run_eval

    pauses = []
    monkeypatch.setattr(run_eval, "sleep", pauses.append)

    class Generator:
        calls = 0

        def generate(self, question, hits):
            self.calls += 1
            if self.calls == 1:
                raise GenerationFailed("Rate limited") from APIError(429, {"error": {"details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7.5s"},
                ]}})
            return GenerationResult()

    generator = Generator()
    assert run_eval.generate_with_retry(generator, "Question?", []) == GenerationResult()
    assert generator.calls == 2 and pauses == [7.5]
