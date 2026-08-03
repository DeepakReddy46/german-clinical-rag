"""Core data contracts for extraction, retrieval, and answering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ExtractedPage:
    document_id: str
    source_title: str
    source_url: str
    page_number: int
    text: str
    headings: tuple[str, ...] = ()


@dataclass(frozen=True)
class NormalizedPage:
    document_id: str
    source_title: str
    source_url: str
    page_number: int
    text_original: str
    text_normalized: str
    section_title: str | None
    headings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    source_title: str
    source_url: str
    section_title: str | None
    page_start: int
    page_end: int
    text: str
    token_count: int


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    rank: int
    dense_score: float | None = None
    lexical_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class AnswerResult:
    question_id: int | None
    question: str
    status: Literal["answered", "refused", "error"]
    answer_de: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    support_score: float | None = None
    refusal_reason: str | None = None
    latency_ms: int = 0
