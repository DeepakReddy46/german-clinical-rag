"""Normalization unit tests."""

from __future__ import annotations

from clinical_rag.models import ExtractedPage
from clinical_rag.normalization import (
    detect_boilerplate_lines,
    normalize_pages,
    normalize_text,
    remove_boilerplate_lines,
)


def test_normalize_text_joins_hyphenated_linebreaks_and_keeps_umlauts():
    text = "Zervixkarzi-\nnom und Maßnahme mit ß"
    assert "Zervixkarzinom" in normalize_text(text)
    assert "ß" in normalize_text(text)


def test_boilerplate_removal_is_conservative():
    pages = [
        ExtractedPage(
            document_id="d",
            source_title="t",
            source_url="u",
            page_number=i,
            text=f"AWMF Leitlinie\nInhalt Seite {i}\nAWMF Leitlinie",
        )
        for i in range(1, 12)
    ]
    boilerplate = detect_boilerplate_lines(pages, min_fraction=0.5)
    assert "awmf leitlinie" in boilerplate
    cleaned = remove_boilerplate_lines(pages[0].text, boilerplate)
    assert "Inhalt Seite 1" in cleaned
    assert "AWMF Leitlinie" not in cleaned


def test_normalize_pages_propagates_section_titles():
    pages = [
        ExtractedPage(
            document_id="d",
            source_title="t",
            source_url="u",
            page_number=1,
            text="1. Screening\nText A",
            headings=("1. Screening",),
        ),
        ExtractedPage(
            document_id="d",
            source_title="t",
            source_url="u",
            page_number=2,
            text="Fortsetzung ohne neue Ueberschrift",
            headings=(),
        ),
    ]
    normalized = normalize_pages(pages)
    assert normalized[0].section_title == "1. Screening"
    assert normalized[1].section_title == "1. Screening"


def test_normalize_pages_prefers_numbered_heading_over_body_fragment():
    pages = [
        ExtractedPage(
            document_id="d",
            source_title="t",
            source_url="u",
            page_number=1,
            text="1. Screening\nText",
            headings=("44938 Frauen", "1. Screening"),
        ),
    ]
    normalized = normalize_pages(pages)
    assert normalized[0].section_title == "1. Screening"
