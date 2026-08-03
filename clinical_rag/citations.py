"""Citation validation and formatting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from clinical_rag.models import Chunk, RetrievedChunk


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    document_id: str
    registry_label: str
    page_start: int
    page_end: int
    section_title: str | None
    formatted: str


@dataclass(frozen=True)
class CitationValidation:
    valid: bool
    citations: tuple[Citation, ...]
    accepted_ids: tuple[str, ...]
    rejected_ids: tuple[str, ...]
    reason: str = ""


def format_citation(
    chunk: Chunk,
    *,
    registry_number: str = "015-027OL",
) -> str:
    """Human-readable citation line for a retrieved chunk."""
    if chunk.page_start == chunk.page_end:
        pages = f"S. {chunk.page_start}"
    else:
        pages = f"S. {chunk.page_start}–{chunk.page_end}"
    section = chunk.section_title or "Unbekannt"
    return (
        f"[Quelle: AWMF {registry_number}, {pages}, Abschnitt „{section}“, Chunk {chunk.chunk_id}]"
    )


def validate_citations(
    cited_chunk_ids: Sequence[str],
    retrieved: Sequence[RetrievedChunk] | Sequence[Chunk],
    *,
    registry_number: str = "015-027OL",
    require_at_least_one: bool = True,
) -> CitationValidation:
    """
    Accept only citation IDs that appear in the retrieved set.

    Unknown / hallucinated IDs are rejected. Does not invent replacements.
    """
    chunk_by_id: dict[str, Chunk] = {}
    for item in retrieved:
        chunk = item.chunk if isinstance(item, RetrievedChunk) else item
        chunk_by_id[chunk.chunk_id] = chunk

    accepted: list[Citation] = []
    rejected: list[str] = []
    seen: set[str] = set()

    for raw_id in cited_chunk_ids:
        chunk_id = str(raw_id).strip()
        if not chunk_id or chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunk = chunk_by_id.get(chunk_id)
        if chunk is None:
            rejected.append(chunk_id)
            continue
        accepted.append(
            Citation(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                registry_label=registry_number,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section_title=chunk.section_title,
                formatted=format_citation(chunk, registry_number=registry_number),
            )
        )

    if rejected:
        return CitationValidation(
            valid=False,
            citations=tuple(accepted),
            accepted_ids=tuple(c.chunk_id for c in accepted),
            rejected_ids=tuple(rejected),
            reason=f"Unbekannte Citation-IDs: {', '.join(rejected)}",
        )
    if require_at_least_one and not accepted:
        return CitationValidation(
            valid=False,
            citations=(),
            accepted_ids=(),
            rejected_ids=(),
            reason="Keine gültigen Citation-IDs angegeben.",
        )
    return CitationValidation(
        valid=True,
        citations=tuple(accepted),
        accepted_ids=tuple(c.chunk_id for c in accepted),
        rejected_ids=(),
        reason="ok",
    )
