"""Offline policy questions with rules gated on retrieved source text."""

from collections.abc import Sequence
from dataclasses import dataclass

from .qa import GenerationResult, LLMAnswer, LLMCitation
from .schemas import RetrievedChunk, VerdictType


DEMO_PDF = "new_india_mediclaim.pdf"


@dataclass(frozen=True)
class DemoQuestion:
    label: str
    question: str
    evidence: tuple[tuple[str, str, str], ...] = ()


DEMO_QUESTIONS = (
    DemoQuestion(
        "Cataract sub-limit",
        "What is the cataract surgery limit per eye under clause 3.3?",
        (("3.3", "Our liability", "maximum of Rs. 50,000."),),
    ),
    DemoQuestion(
        "Room caps and deductions",
        "What are the daily room rent and ICU limits under clause 3.1, and when does a higher "
        "room category reduce associated medical expenses under the base policy?",
        (
            ("3.1", "| 3.1 (a) |", "1% of the Sum Insured per day |"),
            ("3.1", "| 3.1(b) |", "2% of the Sum Insured per day. |"),
            ("3.2", "Proportionate Deduction is applicable", "Hospital’s schedule of charges / tariff."),
            ("3.13", "On payment of additional Premium", "as stated in the Schedule."),
        ),
    ),
    DemoQuestion(
        "Personal claim status",
        "Has my reimbursement already been deposited into my bank account?",
    ),
)


class DemoAnswerGenerator:
    """Extract the complete supporting quote for each rule from the final hits."""

    model_name = "offline policy excerpts"

    def __init__(self, demo: DemoQuestion) -> None:
        self.demo = demo

    def generate(self, question: str, retrieved_chunks: Sequence[RetrievedChunk]) -> GenerationResult:
        if question != self.demo.question or not self.demo.evidence:
            return GenerationResult()
        citations = []
        for clause, start, end in self.demo.evidence:
            for hit in retrieved_chunks:
                chunk = hit.chunk
                if chunk.clause_id != clause:
                    continue
                first = chunk.text.find(start)
                last = chunk.text.find(end, first + len(start)) if first >= 0 else -1
                if last >= 0:
                    citations.append(LLMCitation(chunk_id=chunk.chunk_id, quote=chunk.text[first:last + len(end)]))
                    break
            else:
                return GenerationResult()
        return GenerationResult(LLMAnswer(
            verdict=VerdictType.CONDITIONALLY_COVERED,
            answer="The policy sets the following limits and conditions.",
            key_limits_or_conditions=[citation.quote.strip("| ").replace(" | ", " · ") for citation in citations],
            waiting_period=None,
            citations=citations,
            abstained=False,
        ))
