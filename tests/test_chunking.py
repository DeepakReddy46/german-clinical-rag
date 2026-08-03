"""Chunking unit tests."""

from __future__ import annotations

import pytest

from clinical_rag.chunking import (
    E5_MODEL_MAX_TOKENS,
    _token_tail,
    build_chunks,
    contextualized_passage_token_count,
    count_tokens,
    format_passage_for_embedding,
    stable_chunk_id,
    validate_chunks,
)
from clinical_rag.models import Chunk, NormalizedPage


def _page(
    number: int,
    text: str,
    section: str | None,
    headings: tuple[str, ...] = (),
) -> NormalizedPage:
    return NormalizedPage(
        document_id="awmf-015-027ol",
        source_title="S3-Leitlinie: Prävention des Zervixkarzinoms",
        source_url="https://example.test/guideline.pdf",
        page_number=number,
        text_original=text,
        text_normalized=text,
        section_title=section,
        headings=headings,
    )


def test_stable_chunk_ids_are_deterministic_without_ordinal():
    first = stable_chunk_id(
        document_id="doc",
        page_start=1,
        page_end=1,
        section_title="Screening",
        text="Hallo",
    )
    second = stable_chunk_id(
        document_id="doc",
        page_start=1,
        page_end=1,
        section_title="Screening",
        text="Hallo",
    )
    third = stable_chunk_id(
        document_id="doc",
        page_start=1,
        page_end=1,
        section_title="Screening",
        text="Hallo anders",
    )
    assert first == second
    assert first != third
    assert len(first) == 16


def test_build_chunks_preserves_provenance_and_non_empty_text():
    pages = [
        _page(
            1,
            "1. Screening\n\nFrauen von 20 bis 34 Jahren erhalten jaehrlich eine Zytologie. " * 20,
            "1. Screening",
            ("1. Screening",),
        ),
        _page(
            2,
            "Fortsetzung zum Screening mit weiteren Hinweisen zur Untersuchung. " * 20,
            "1. Screening",
        ),
    ]
    chunks = build_chunks(pages)
    assert chunks
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(chunk.page_start <= chunk.page_end for chunk in chunks)
    assert all(chunk.document_id == "awmf-015-027ol" for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_format_passage_for_embedding_includes_metadata():
    chunk = Chunk(
        chunk_id="abc",
        document_id="awmf-015-027ol",
        source_title="S3-Leitlinie: Prävention des Zervixkarzinoms",
        source_url="https://example.test/guideline.pdf",
        section_title="Screening 20-34",
        page_start=10,
        page_end=11,
        text="Zytologie jaehrlich.",
        token_count=5,
    )
    passage = format_passage_for_embedding(chunk)
    assert "Dokument:" in passage
    assert "Abschnitt: Screening 20-34" in passage
    assert "Seiten: 10-11" in passage
    assert "Zytologie jaehrlich." in passage


def test_contextualized_passages_fit_e5_limit():
    pages = [
        _page(
            10,
            ("Frauen ab 35 Jahren sollen alle drei Jahre eine Ko-Testung erhalten. " * 80),
            "3. Screening ab 35",
        ),
        _page(
            11,
            ("Die Untersuchung umfasst HPV-Test und Zytologie im gleichen Intervall. " * 80),
            "3. Screening ab 35",
        ),
        _page(
            12,
            ("Bei positivem HPV-Befund folgt die Abklaerung laut Leitlinie. " * 80),
            "3. Screening ab 35",
        ),
    ]
    chunks = build_chunks(pages)
    assert chunks
    for chunk in chunks:
        ctx = contextualized_passage_token_count(chunk)
        assert ctx <= E5_MODEL_MAX_TOKENS, (chunk.page_start, chunk.page_end, ctx)


def test_token_tail_overlap_is_bounded():
    text = "Wort " * 200
    tail = _token_tail(text, max_tokens=80, model_name="intfloat/multilingual-e5-base")
    assert count_tokens(tail) <= 80
    assert tail


def test_no_exact_duplicate_chunk_texts():
    pages = [
        _page(1, ("Abschnitt A mit Screeninghinweisen fuer junge Frauen. " * 40), "A"),
        _page(2, ("Abschnitt B mit zusaetzlichen Hinweisen zur Zytologie. " * 40), "A"),
        _page(3, ("Abschnitt C ergaenzt die Empfehlungen zur Kontrolle. " * 40), "A"),
    ]
    chunks = build_chunks(pages)
    texts = [chunk.text for chunk in chunks]
    assert len(texts) == len(set(texts))


def test_page_provenance_uses_only_included_units():
    pages = [
        _page(5, "Nur Seite fuenf enthaelt diesen Satz zur jaehrlichen Zytologie.", "S"),
        _page(6, "Nur Seite sechs enthaelt diesen Satz zur Ko-Testung ab 35.", "S"),
    ]
    chunks = build_chunks(
        pages,
        {
            "target_tokens": 80,
            "overlap_tokens": 10,
            "min_tokens": 5,
            "max_tokens": 200,
            "model_max_tokens": 512,
            "include_section_in_embedding": True,
        },
    )
    # With small targets, pages should stay separate or span only adjacent included pages.
    for chunk in chunks:
        assert chunk.page_start >= 5
        assert chunk.page_end <= 6
        if "jaehrlichen Zytologie" in chunk.text and "Ko-Testung" not in chunk.text:
            assert chunk.page_start == chunk.page_end == 5
        if "Ko-Testung" in chunk.text and "jaehrlichen Zytologie" not in chunk.text:
            assert chunk.page_start == chunk.page_end == 6


def test_validate_chunks_rejects_duplicate_text():
    chunk = Chunk(
        chunk_id="one",
        document_id="d",
        source_title="t",
        source_url="u",
        section_title="s",
        page_start=1,
        page_end=1,
        text="gleicher Text",
        token_count=2,
    )
    duplicate = Chunk(
        chunk_id="two",
        document_id="d",
        source_title="t",
        source_url="u",
        section_title="s",
        page_start=2,
        page_end=2,
        text="gleicher Text",
        token_count=2,
    )
    with pytest.raises(RuntimeError, match="Duplicate chunk text"):
        validate_chunks(
            [chunk, duplicate],
            min_tokens=1,
            max_tokens=100,
            model_max_tokens=512,
        )


def test_overlap_preserves_source_page_provenance():
    """Overlap text from page N must move page_start back to N, not omit it."""
    pages = [
        _page(
            10,
            ("Dies ist der ausfuehrliche Text von Seite zehn mit vielen Screeningdetails. " * 25),
            "Abschnitt A",
        ),
        _page(
            11,
            ("Dies ist der ausfuehrliche Text von Seite elf mit weiteren Screeningdetails. " * 25),
            "Abschnitt A",
        ),
    ]
    chunks = build_chunks(
        pages,
        {
            "target_tokens": 120,
            "overlap_tokens": 40,
            "min_tokens": 20,
            "max_tokens": 300,
            "model_max_tokens": 512,
            "include_section_in_embedding": True,
        },
    )
    assert len(chunks) >= 2
    # Any chunk that still contains distinctive page-10 wording must include page 10.
    page10_marker = "Seite zehn"
    for chunk in chunks:
        if page10_marker in chunk.text:
            assert chunk.page_start <= 10 <= chunk.page_end, (
                chunk.chunk_id,
                chunk.page_start,
                chunk.page_end,
                chunk.text[:120],
            )


def test_section_boundary_packing_keeps_single_section():
    pages = [
        _page(20, ("Abschnitt Alpha Inhalt zur Zytologie und Intervallen. " * 30), "Alpha"),
        _page(21, ("Abschnitt Beta Inhalt zur Impfung und Primaerpraevention. " * 30), "Beta"),
    ]
    chunks = build_chunks(
        pages,
        {
            "target_tokens": 200,
            "overlap_tokens": 40,
            "min_tokens": 20,
            "max_tokens": 400,
            "model_max_tokens": 512,
            "include_section_in_embedding": True,
        },
    )
    assert chunks
    for chunk in chunks:
        has_alpha = "Abschnitt Alpha" in chunk.text or chunk.section_title == "Alpha"
        has_beta = "Abschnitt Beta" in chunk.text or chunk.section_title == "Beta"
        # Text from both section bodies must not co-occur.
        alpha_body = "Alpha Inhalt" in chunk.text
        beta_body = "Beta Inhalt" in chunk.text
        assert not (alpha_body and beta_body), chunk.text[:160]
        if chunk.section_title == "Alpha":
            assert not beta_body
        if chunk.section_title == "Beta":
            assert not alpha_body
        assert has_alpha or has_beta
