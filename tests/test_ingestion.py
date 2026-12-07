from pathlib import Path

import pytest
from pydantic import ValidationError
from reportlab.pdfgen.canvas import Canvas

from policy_lens.ingestion import ingest_pdf
from policy_lens.schemas import PolicyChunk


@pytest.fixture
def sample_policy(tmp_path: Path) -> Path:
    path = tmp_path / "sample_policy.pdf"
    pdf = Canvas(str(path), pagesize=(600, 800), invariant=True)

    def margins(page: int) -> None:
        pdf.setFont("Helvetica", 10)
        pdf.drawString(40, 770, "SAMPLE INSURER | IRDAI 999")
        pdf.drawString(40, 25, f"UIN SAMPLE-100 | Page {page} of 3")

    margins(1)
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(40, 675, "SECTION A: BENEFITS")
    pdf.setFont("Helvetica", 11)
    pdf.drawString(40, 645, "4.1 Cataract sub-limit")
    pdf.drawString(40, 625, "The sub-limit per eye appears in the table.")
    for x in (40, 260, 440):
        pdf.line(x, 518, x, 595)
    for y in (518, 544, 570, 595):
        pdf.line(40, y, 440, y)
    for y, label, limit in (
        (578, "Procedure", "Limit per eye"),
        (552, "Cataract", "INR 40,000"),
        (526, "Retinal surgery", "INR 60,000"),
    ):
        pdf.drawString(48, y, label)
        pdf.drawString(268, y, limit)
    pdf.drawString(40, 472, "The limit applies per policy year.")
    pdf.showPage()

    margins(2)
    pdf.drawString(40, 680, "Claims remain subject to the sum insured.")
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(40, 645, "Section B: Exclusions")
    pdf.setFont("Helvetica", 11)
    pdf.drawString(40, 620, "Pre-existing diseases (Code- Excl01)")
    pdf.drawString(40, 598, "The waiting period is 36 months.")
    pdf.drawString(40, 560, "5.2.1 Additional requirements")
    pdf.drawString(40, 538, "Applicable only to renewal.")
    pdf.showPage()

    margins(3)
    pdf.drawString(40, 680, "D.3 Notification and claims")
    pdf.drawString(40, 655, "Send supporting documents when requested.")
    pdf.save()
    return path


def test_tables_keep_cells_and_inherit_source_metadata(sample_policy: Path) -> None:
    chunks = ingest_pdf(sample_policy)
    table, = [chunk for chunk in chunks if chunk.chunk_type == "table"]
    assert table.text.splitlines() == [
        "| Procedure | Limit per eye |",
        "| --- | --- |",
        "| Cataract | INR 40,000 |",
        "| Retinal surgery | INR 60,000 |",
    ]
    assert (table.page_number, table.section_title, table.clause_id) == (1, "SECTION A: BENEFITS", "4.1")
    assert table.policy_name == "sample policy"
    assert all("INR 40,000" not in chunk.text for chunk in chunks if chunk.chunk_type == "text")
    assert next(chunk for chunk in chunks if "limit applies" in chunk.text).clause_id == "4.1"
    assert ingest_pdf(sample_policy) == chunks


def test_repeated_margins_are_stripped_and_clause_context_survives(sample_policy: Path) -> None:
    chunks = ingest_pdf(sample_policy)
    assert all("IRDAI" not in chunk.text and "UIN SAMPLE" not in chunk.text for chunk in chunks)
    continuation = next(chunk for chunk in chunks if "Claims remain subject" in chunk.text)
    assert (continuation.page_number, continuation.clause_id) == (2, "4.1")
    waiting = next(chunk for chunk in chunks if "36 months" in chunk.text)
    assert (waiting.page_number, waiting.section_title, waiting.clause_id) == (
        2, "Section B: Exclusions", "Excl 01"
    )
    assert next(chunk for chunk in chunks if "renewal" in chunk.text).clause_id == "5.2.1"
    assert next(chunk for chunk in chunks if "supporting documents" in chunk.text).clause_id == "D.3"


def test_long_clause_splits_with_overlap_but_table_stays_whole(tmp_path: Path, sample_policy: Path) -> None:
    path = tmp_path / "long.pdf"
    pdf = Canvas(str(path), pagesize=(600, 800), invariant=True)
    for offset, line in enumerate((
        "4.1 Benefits apply to the insured person after admission.",
        "The ward limit depends on the selected plan and deductible.",
        "Submit bills within the period stated in the schedule.",
        "4.2 This separate clause applies to the next renewal.",
    )):
        pdf.drawString(40, 680 - offset * 22, line)
    pdf.save()
    chunks = ingest_pdf(path, chunk_size=72)
    pieces = [chunk.text for chunk in chunks if chunk.clause_id == "4.1"]
    assert len(pieces) >= 3
    assert all(len(piece) <= 72 for piece in pieces)
    assert any(pieces[0].endswith(pieces[1][:size]) for size in range(5, 17))
    assert chunks[-1].clause_id == "4.2"
    assert "Submit" in " ".join(pieces)
    tables = [chunk for chunk in ingest_pdf(sample_policy, chunk_size=72) if chunk.chunk_type == "table"]
    assert len(tables) == 1 and tables[0].char_count > 72


def test_chunk_validates_strict_types_and_character_count(sample_policy: Path) -> None:
    chunk = ingest_pdf(sample_policy)[0]
    with pytest.raises(ValidationError):
        PolicyChunk.model_validate({**chunk.model_dump(), "page_number": "1"})
    with pytest.raises(ValidationError, match="char_count"):
        PolicyChunk.model_validate({**chunk.model_dump(), "char_count": 1})
