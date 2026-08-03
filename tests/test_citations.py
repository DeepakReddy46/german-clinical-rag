"""Citation validation unit tests."""

from __future__ import annotations

from clinical_rag.citations import format_citation, validate_citations
from clinical_rag.models import Chunk, RetrievedChunk


def _chunk(chunk_id: str, page: int = 42) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="awmf-015-027ol",
        source_title="S3-Leitlinie",
        source_url="https://example.test/guideline.pdf",
        section_title="5.1 Einleitung",
        page_start=page,
        page_end=page + 1,
        text="HPV-Impfung ist Primärprävention.",
        token_count=8,
    )


def test_format_citation_includes_registry_pages_section_and_chunk():
    text = format_citation(_chunk("abc123"), registry_number="015-027OL")
    assert "AWMF 015-027OL" in text
    assert "S. 42–43" in text
    assert "5.1 Einleitung" in text
    assert "Chunk abc123" in text


def test_validate_citations_rejects_hallucinated_ids():
    retrieved = [
        RetrievedChunk(chunk=_chunk("real1"), rank=1, dense_score=0.9),
        RetrievedChunk(chunk=_chunk("real2", page=50), rank=2, dense_score=0.8),
    ]
    result = validate_citations(["real1", "fake99"], retrieved)
    assert result.valid is False
    assert result.accepted_ids == ("real1",)
    assert result.rejected_ids == ("fake99",)


def test_validate_citations_accepts_retrieved_ids_only():
    retrieved = [RetrievedChunk(chunk=_chunk("real1"), rank=1, dense_score=0.9)]
    result = validate_citations(["real1"], retrieved)
    assert result.valid is True
    assert len(result.citations) == 1
    assert result.citations[0].chunk_id == "real1"
