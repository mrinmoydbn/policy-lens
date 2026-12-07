"""Validated data shared by ingestion, indexing, and retrieval."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class PolicyChunk(StrictModel):
    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    policy_name: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    section_title: str = Field(min_length=1)
    clause_id: str | None = None
    chunk_type: Literal["text", "table"]
    text: str = Field(min_length=1)
    char_count: int = Field(ge=1)

    @model_validator(mode="after")
    def check_char_count(self) -> Self:
        if self.char_count != len(self.text):
            raise ValueError("char_count must equal the length of text")
        return self


class RetrievedChunk(StrictModel):
    chunk: PolicyChunk
    bm25_score: float | None = None
    vector_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    retrieval_sources: list[str] = Field(default_factory=list)


class RetrievalDebugTrace(StrictModel):
    bm25_top_k: list[RetrievedChunk] = Field(default_factory=list)
    vector_top_k: list[RetrievedChunk] = Field(default_factory=list)
    fused_top_k: list[RetrievedChunk] = Field(default_factory=list)
    reranked_top_k: list[RetrievedChunk] = Field(default_factory=list)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
