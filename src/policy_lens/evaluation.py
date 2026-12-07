"""Ground-truth contracts, benchmark metrics, and Markdown reporting."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, TypeAdapter, model_validator

from .retrieval import RetrievalMode
from .schemas import PolicyAnswer, PolicyChunk, RetrievedChunk, StrictModel, VerdictType


MODES = (
    RetrievalMode.BM25_ONLY, RetrievalMode.VECTOR_ONLY,
    RetrievalMode.HYBRID_RRF, RetrievalMode.HYBRID_RERANK,
)
TOP_K = 5
CATEGORIES = {
    "exact_sub_limit": "Exact sub-limits and tables",
    "exact_clause": "Exact clauses and waiting periods",
    "semantic": "Semantic paraphrases",
    "compound": "Compound queries",
    "unanswerable": "Unanswerable",
}
NonemptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PageNumber = Annotated[int, Field(ge=1)]


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


class EvidenceTarget(StrictModel):
    page: PageNumber
    clause: NonemptyText | None = None
    source_clause: NonemptyText | None = None
    anchor: NonemptyText

    def matches(self, chunk: PolicyChunk) -> bool:
        return (
            chunk.page_number == self.page
            and (self.clause is None or self.clause == chunk.clause_id)
            and normalized(self.anchor) in normalized(chunk.text)
        )

    def label(self) -> str:
        reference = self.source_clause or self.clause
        clause = f" / {reference}" if reference else ""
        return f'p{self.page}{clause} ("{self.anchor}")'


class EvalQuestion(StrictModel):
    id: Annotated[str, Field(pattern=r"^[a-z]+-[0-9]{2}$")]
    pdf_filename: Annotated[str, Field(pattern=r"^[a-z0-9_]+\.pdf$")]
    category: Literal["exact_sub_limit", "exact_clause", "semantic", "compound", "unanswerable"]
    question: NonemptyText
    expected_pages: list[PageNumber]
    expected_clauses: list[NonemptyText]
    expected_keywords: list[NonemptyText]
    expected_verdict: VerdictType
    should_abstain: bool
    evidence_targets: list[EvidenceTarget]

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        if self.should_abstain != (self.category == "unanswerable"):
            raise ValueError("Only unanswerable questions should abstain")
        if self.should_abstain != (self.expected_verdict == VerdictType.NOT_SPECIFIED):
            raise ValueError("Expected verdict and abstention disagree")
        if self.should_abstain == bool(self.evidence_targets):
            raise ValueError("Only answerable questions must have evidence targets")
        if self.should_abstain == bool(self.expected_keywords):
            raise ValueError("Only answerable questions must have expected keywords")
        if self.expected_pages != sorted({target.page for target in self.evidence_targets}):
            raise ValueError("Expected pages must match evidence targets")
        source_clauses = {target.source_clause or target.clause for target in self.evidence_targets}
        if set(self.expected_clauses) != source_clauses - {None}:
            raise ValueError("Expected clauses must match evidence targets")
        for labels in (self.expected_clauses, self.expected_keywords):
            if len(labels) != len(set(labels)):
                raise ValueError("Expected labels must be unique")
        keys = {(target.page, target.clause, normalized(target.anchor)) for target in self.evidence_targets}
        if len(keys) != len(self.evidence_targets):
            raise ValueError("Evidence targets must be unique")
        return self


def load_questions(path: Path) -> list[EvalQuestion]:
    questions = TypeAdapter(list[EvalQuestion]).validate_json(path.read_bytes())
    if not questions or len({question.id for question in questions}) != len(questions):
        raise ValueError("Provide a nonempty dataset with unique question IDs")
    return questions


@dataclass(frozen=True)
class RetrievalScore:
    hit: float
    recall: float
    reciprocal_rank: float
    missing: tuple[EvidenceTarget, ...]


def score_retrieval(
    question: EvalQuestion, hits: Sequence[RetrievedChunk], *, k: int = TOP_K
) -> RetrievalScore | None:
    if k < 1:
        raise ValueError("k must be at least 1")
    if not question.evidence_targets:
        return None

    found: set[int] = set()
    reciprocal_rank = 0.0
    for rank, hit in enumerate(hits[:k], start=1):
        found.update(i for i, target in enumerate(question.evidence_targets) if target.matches(hit.chunk))
        if found and not reciprocal_rank:
            reciprocal_rank = 1 / rank
    missing = tuple(target for i, target in enumerate(question.evidence_targets) if i not in found)
    return RetrievalScore(float(bool(found)), len(found) / len(question.evidence_targets), reciprocal_rank, missing)


@dataclass(frozen=True)
class RetrievalRun:
    question: EvalQuestion
    mode: RetrievalMode
    hits: Sequence[RetrievedChunk]
    latency_ms: float
    score: RetrievalScore | None


@dataclass(frozen=True)
class QARun:
    question: EvalQuestion
    answer: PolicyAnswer
    latency_ms: float
    estimated_cost_usd: float


@dataclass(frozen=True)
class QAMetrics:
    verdict_accuracy: float
    citation_verification_rate: float | None
    abstention_accuracy: float
    dropped_citations: int
    average_latency_ms: float
    cost_per_thousand_usd: float


def score_qa(runs: Sequence[QARun]) -> QAMetrics:
    verified = sum(citation.verified for run in runs for citation in run.answer.citations)
    dropped = sum(run.answer.unverified_citations_dropped for run in runs)
    attempts = sum(len(run.answer.citations) for run in runs) + dropped
    return QAMetrics(
        verdict_accuracy=mean(run.answer.verdict == run.question.expected_verdict for run in runs),
        citation_verification_rate=verified / attempts if attempts else None,
        abstention_accuracy=mean(run.answer.abstained == run.question.should_abstain for run in runs),
        dropped_citations=dropped,
        average_latency_ms=mean(run.latency_ms for run in runs),
        cost_per_thousand_usd=1_000 * mean(run.estimated_cost_usd for run in runs),
    )


def _percent(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "N/A"


def retrieval_table(runs: Sequence[RetrievalRun]) -> str:
    lines = [
        "| Mode | Scored / run | Hit Rate@5 | Recall@5 | MRR@5 | Avg retrieval (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in MODES:
        selected = [run for run in runs if run.mode == mode]
        if not selected:
            continue
        scores = [run.score for run in selected if run.score is not None]
        hit = _percent(mean(score.hit for score in scores)) if scores else "N/A"
        recall = _percent(mean(score.recall for score in scores)) if scores else "N/A"
        mrr = f"{mean(score.reciprocal_rank for score in scores):.3f}" if scores else "N/A"
        latency = mean(run.latency_ms for run in selected)
        lines.append(f"| `{mode.value}` | {len(scores)} / {len(selected)} | {hit} | {recall} | {mrr} | {latency:.2f} |")
    return "\n".join(lines)


def _excerpt(chunk: PolicyChunk) -> str:
    text = " ".join("".join(char if char.isprintable() else " " for char in chunk.text).split())
    excerpt = text[:105] + ("…" if len(text) > 105 else "")
    return excerpt.replace("|", "¦")


def _failure_lines(runs: Sequence[RetrievalRun]) -> list[str]:
    by_id: dict[str, list[RetrievalRun]] = {}
    for run in runs:
        if run.score is not None:
            by_id.setdefault(run.question.id, []).append(run)
    failures = sorted(
        (group for group in by_id.values() if any(run.score.missing for run in group)),
        key=lambda group: (
            mean(run.score.recall for run in group), mean(run.score.reciprocal_rank for run in group),
            group[0].question.id,
        ),
    )
    if not failures:
        return ["Every mode retrieved all labeled evidence within five results."]

    lines = []
    for group in failures[:6]:
        question = group[0].question
        expected = "; ".join(target.label() for target in question.evidence_targets)
        lines.extend([
            f"### {question.id} · {CATEGORIES[question.category]}",
            "",
            f"{question.question} (`{question.pdf_filename}`)",
            "",
            f"**Expected evidence** · {expected}",
            f"**Expected answer details** · {', '.join(question.expected_keywords)}",
            "",
            "| Mode | Recall@5 | Retrieved in rank order | First result excerpt | Missing references |",
            "| --- | ---: | --- | --- | --- |",
        ])
        for run in group:
            retrieved = " → ".join(
                f"p{hit.chunk.page_number} / {hit.chunk.clause_id or 'unnumbered'} ({hit.chunk.chunk_type})"
                for hit in run.hits
            ) or "no chunks"
            excerpt = _excerpt(run.hits[0].chunk) if run.hits else "—"
            missing = "; ".join(target.label().replace("|", "¦") for target in run.score.missing) or "—"
            lines.append(f"| `{run.mode}` | {_percent(run.score.recall)} | {retrieved} | {excerpt} | {missing} |")
        lines.append("")
    return lines


def render_report(
    runs: Sequence[RetrievalRun], qa_runs: Sequence[QARun], *, embedding: str, reranker: str, generator: str | None
) -> str:
    lines = [
        "# Policy Lens benchmark", "",
        f"Embedding `{embedding}` · Reranker `{reranker}`", "",
        "Each mode runs on all questions. Hit Rate, Recall, and MRR are macro-averaged over answerable questions. "
        "Pages are one-based PDF file positions. A match requires the page, the indexed clause when annotated, "
        "and the evidence text anchor. Printed clause labels can be more specific than indexed clauses. "
        "Recall counts distinct labeled targets. Latency includes all questions after model warm-up and excludes "
        "indexing and report generation.", "",
    ]
    if generator == "mock":
        lines.extend(["Offline dry run. Hashing and the abstaining mock exercise the pipeline and metric wiring.", ""])
    lines.extend(["## Retrieval comparison", "", retrieval_table(runs), "", "## By category", ""])
    for category, label in CATEGORIES.items():
        subset = [run for run in runs if run.question.category == category]
        if subset:
            lines.extend([f"### {label}", "", retrieval_table(subset), ""])

    if qa_runs:
        qa = score_qa(qa_runs)
        unanswerable = [run.answer.abstained for run in qa_runs if run.question.should_abstain]
        grounded = [run.answer.abstained for run in qa_runs if not run.question.should_abstain]
        lines.extend([
            "## End-to-end QA", "",
            f"Generator `{generator}` · `hybrid_rerank` · {len(qa_runs)} questions", "",
            "| Metric | Value |", "| --- | ---: |",
            f"| Verdict accuracy | {_percent(qa.verdict_accuracy)} |",
            f"| Citation verification rate | {_percent(qa.citation_verification_rate)} |",
            f"| Abstention accuracy | {_percent(qa.abstention_accuracy)} |",
            f"| Unanswerable abstention rate | {_percent(mean(unanswerable) if unanswerable else None)} |",
            f"| Answerable false abstention rate | {_percent(mean(grounded) if grounded else None)} |",
            f"| Dropped hallucinated citations | {qa.dropped_citations} |",
            f"| Avg end-to-end latency (ms) | {qa.average_latency_ms:.2f} |",
            f"| Estimated cost per 1,000 queries (USD) | ${qa.cost_per_thousand_usd:.6f} |", "",
            "Citation rate counts verified quotes over all proposed citations. Question verdict and abstention "
            "score exact labels. The latency includes retrieval, generation, verification, and retry waits, "
            "and excludes configured pacing between questions. Cost uses the generator's configured pricing.", "",
        ])
    lines.extend([
        "## Automatic failure analysis", "",
        "Up to six grounded queries ranked by lowest average evidence recall across the four modes, "
        "then by reciprocal rank and question ID.", "",
        *_failure_lines(runs),
    ])
    return "\n".join(lines).rstrip() + "\n"
