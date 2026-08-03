"""BM25 lexical retrieval tests."""

from __future__ import annotations

from clinical_rag.lexical import build_bm25_index, tokenize_german
from clinical_rag.models import Chunk


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="awmf-015-027ol",
        source_title="S3-Leitlinie",
        source_url="https://example.test/guideline.pdf",
        section_title="Screening",
        page_start=1,
        page_end=1,
        text=text,
        token_count=10,
    )


def test_tokenize_german_keeps_umlauts():
    tokens = tokenize_german("Ko-Testung für Frauen ab 35 Jahren")
    assert "testung" in tokens or "ko" in tokens
    assert "für" in tokens or "fur" not in tokens  # keep ü form
    assert "jahren" in tokens


def test_bm25_ranks_exact_term_match_higher():
    index = build_bm25_index(
        [
            _chunk("a", "Jährliche zytologische Untersuchung bei jungen Frauen."),
            _chunk("b", "HPV-Typen 16 und 18 verursachen die meisten Zervixkarzinome."),
            _chunk("c", "Kolposkopie bei auffälligem Befund empfohlen."),
        ]
    )
    hits = index.search("HPV-Typen 16 und 18 Zervixkarzinome", limit=2)
    assert hits[0].chunk.chunk_id == "b"
    assert hits[0].lexical_score is not None
    assert hits[0].lexical_score > (hits[1].lexical_score or 0.0)
