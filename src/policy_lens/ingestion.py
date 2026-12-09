"""Extract page-local policy clauses and Markdown tables from text-layer PDFs."""

import math
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import pdfplumber
import pymupdf as fitz

from .schemas import PolicyChunk
from .tokenization import EXCLUSION_CODE


DEFAULT_CHUNK_SIZE = 1600
# Bump when extraction or chunk layout changes so the CLI rebuilds old indexes.
INGESTION_VERSION = 2

_CLAUSE = re.compile(
    r"^\s*[(\[]?(?P<id>(?:\d+|[a-z])(?:\.\d+)+)(?=$|[\s:)\]–—-]|\.(?!\d))",
    re.IGNORECASE,
)
_EXCLUSION = re.compile(EXCLUSION_CODE, re.IGNORECASE)
_EXCLUSION_HEADING = re.compile(r"^(?:standard\s+)?exclusions?\b", re.IGNORECASE)
_SECTION = re.compile(r"^(?i:section|part|chapter)\s+\w+\b|^[A-Z0-9]{1,3}[.):]\s+[A-Z]")
_PAGE_NUMBER = re.compile(r"(?:(?:page\s*)?\d+\s*(?:of|/)\s*\d+|page\s*\d+)", re.I)


@dataclass(frozen=True)
class _PageItem:
    text: str
    bbox: tuple[float, float, float, float]
    bold: bool = False
    table: bool = False


def _markdown_table(rows: list[list[str | None]]) -> str:
    cleaned = [
        [" ".join((cell or "").split()).replace("|", r"\|") for cell in row]
        for row in rows
    ]
    cleaned = [row for row in cleaned if any(row)]
    if len(cleaned) < 2 or len(cleaned[0]) < 2:
        return ""
    cleaned.insert(1, ["---"] * len(cleaned[0]))
    return "\n".join("| " + " | ".join(row) + " |" for row in cleaned)


def _read_page(page: fitz.Page, table_page: pdfplumber.page.Page) -> list[_PageItem]:
    tables = [
        _PageItem(markdown, table.bbox, table=True)
        for table in table_page.find_tables()
        if (markdown := _markdown_table(table.extract()))
    ]
    table_boxes = [fitz.Rect(table.bbox) for table in tables]
    items = list(tables)
    for block in page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)[
        "blocks"
    ]:
        for line in block.get("lines", []):
            spans = []
            for span in line["spans"]:
                x0, y0, x1, y1 = span["bbox"]
                midpoint = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2)
                if not any(box.contains(midpoint) for box in table_boxes):
                    spans.append(span)
            text = "".join(span["text"] for span in spans).strip()
            if text:
                items.append(
                    _PageItem(
                        text,
                        line["bbox"],
                        bold=all(span["flags"] & fitz.TEXT_FONT_BOLD for span in spans),
                    )
                )
    return sorted(items, key=lambda item: (round(item.bbox[1], 1), item.bbox[0]))


def _margin_key(item: _PageItem, height: float) -> tuple[str, str] | None:
    if item.table:
        return None
    if item.bbox[1] <= height * 0.12:
        side = "top"
    elif item.bbox[3] >= height * 0.88:
        side = "bottom"
    else:
        return None
    normalized = " ".join(item.text.casefold().split())
    normalized = _PAGE_NUMBER.sub("<page>", normalized)
    if normalized.isdecimal():
        normalized = "<page>"
    return side, normalized


def _is_heading(item: _PageItem) -> bool:
    words = item.text.split()
    if len(words) > 14 or item.text.endswith((".", ";", ",")):
        return False
    return bool(_SECTION.match(item.text) or item.bold or (
        item.text.isupper() and any(char.isalpha() for char in item.text)
    ))


def _split_text(text: str, size: int, overlap: int) -> Iterator[str]:
    """Split an oversized clause near a sentence or word boundary."""
    start = 0
    while len(text) - start > size:
        limit = start + size
        floor = start + max(overlap + 1, size // 2)
        sentence = text.rfind(". ", floor, limit)
        word = text.rfind(" ", floor, limit + 1)
        end = sentence + 1 if sentence != -1 else (word if word != -1 else limit)
        yield text[start:end].strip()
        start = end
        if overlap:
            target = end - overlap
            boundary = text.rfind(" ", max(target - overlap // 2, floor - overlap), target + 1)
            start = boundary + 1 if boundary >= 0 else target
        while text[start:start + 1].isspace():
            start += 1
    if text[start:].strip():
        yield text[start:].strip()


def pdf_document_id(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()[:24]


def ingest_pdf(
    path: Path,
    *,
    policy_name: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap_ratio: float = 0.15,
) -> list[PolicyChunk]:
    """Extract chunks in reading order with a content-derived document ID."""
    if chunk_size < 1 or not 0 <= overlap_ratio < 1:
        raise ValueError("chunk_size must be positive and overlap_ratio must be in [0, 1)")

    doc_id = pdf_document_id(path)
    name = policy_name if policy_name is not None else path.stem.replace("_", " ")
    with fitz.open(path) as pdf, pdfplumber.open(path) as table_pdf:
        pages = []
        for page, table_page in zip(pdf, table_pdf.pages, strict=True):
            try:
                pages.append((page.rect.height, _read_page(page, table_page)))
            finally:
                table_page.close()

    margins: Counter[tuple[str, str]] = Counter()
    for height, items in pages:
        margins.update({key for item in items if (key := _margin_key(item, height))})
    repeated = {key for key, count in margins.items() if count >= max(2, math.ceil(len(pages) * 0.6))}

    chunks: list[PolicyChunk] = []
    section = "Policy wording"
    clause: str | None = None
    pending: list[str] = []
    overlap = int(chunk_size * overlap_ratio)

    def add(text: str, chunk_type: str, clause_id: str | None) -> None:
        chunks.append(
            PolicyChunk(
                chunk_id=f"{doc_id}-{len(chunks) + 1:06d}",
                doc_id=doc_id,
                policy_name=name,
                page_number=page_number,
                section_title=section,
                clause_id=clause_id,
                chunk_type=chunk_type,
                text=text,
                char_count=len(text),
            )
        )

    def flush() -> None:
        for part in _split_text(" ".join(pending), chunk_size, overlap):
            add(part, "text", clause)
        pending.clear()

    for page_number, (height, items) in enumerate(pages, start=1):
        for item in items:
            if _margin_key(item, height) in repeated:
                continue
            if item.table:
                flush()
                codes = {match["exclusion"] for match in _EXCLUSION.finditer(item.text)}
                table_clause = f"Excl {codes.pop()}" if len(codes) == 1 else clause
                add(item.text, "table", table_clause)
                continue
            text = " ".join(item.text.split())
            numbered = _CLAUSE.match(text)
            exclusion = _EXCLUSION.search(text)
            heading = _is_heading(item)
            if numbered or exclusion or heading:
                flush()
                if exclusion:
                    clause = f"Excl {exclusion['exclusion']}"
                elif numbered:
                    clause = numbered["id"].upper()
                elif _SECTION.match(text) or _EXCLUSION_HEADING.match(text) or (
                    heading and (clause is None or text.isupper())
                ):
                    section, clause = text, None
            pending.append(text)
        flush()

    if not chunks:
        raise ValueError(f"No policy text or tables could be extracted from {path.name}")
    return chunks
