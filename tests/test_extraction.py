"""PDF extraction unit tests."""

from __future__ import annotations

from pathlib import Path

import fitz

from clinical_rag.config import AppConfig, load_config
from clinical_rag.pdf_extraction import (
    detect_headings_from_page_dict,
    extract_pages,
    extraction_quality_report,
)


def _write_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "1.1 Screening ab 20 Jahren", fontsize=16)
    page.insert_text(
        (72, 110), "Frauen im Alter von 20 bis 34 Jahren erhalten jaehrlich Zytologie."
    )
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Leitlinie Footer")
    page2.insert_text((72, 110), "Weitere Informationen zur HPV-Testung.")
    doc.save(path)
    doc.close()


def test_extract_pages_are_one_based(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    _write_pdf(pdf_path)
    config = load_config("configs/default.yaml")
    raw = dict(config.raw)
    raw["corpus"] = dict(raw["corpus"])
    raw["corpus"]["local_path"] = str(pdf_path)
    pages = extract_pages(AppConfig(raw=raw, path=config.path))
    assert [page.page_number for page in pages] == [1, 2]
    assert pages[0].document_id == "awmf-015-027ol"
    assert "Screening" in pages[0].text or pages[0].headings


def test_extraction_quality_report_counts_pages(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    _write_pdf(pdf_path)
    config = load_config("configs/default.yaml")
    raw = dict(config.raw)
    raw["corpus"] = dict(raw["corpus"])
    raw["corpus"]["local_path"] = str(pdf_path)
    pages = extract_pages(AppConfig(raw=raw, path=config.path))
    report = extraction_quality_report(pages)
    assert report["page_count"] == 2
    assert report["total_characters"] > 0


def test_detect_headings_from_page_dict_finds_numbered_title():
    page_dict = {
        "blocks": [
            {
                "type": 0,
                "lines": [
                    {
                        "spans": [
                            {"text": "1.2 Ko-Testung", "size": 14.0, "flags": 2**4},
                        ]
                    }
                ],
            }
        ]
    }
    headings = detect_headings_from_page_dict(page_dict)
    assert any("Ko-Testung" in heading for heading in headings)


def test_detect_headings_rejects_body_fragments():
    page_dict = {
        "blocks": [
            {
                "type": 0,
                "lines": [
                    {
                        "spans": [
                            {"text": "44938 Frauen", "size": 11.0, "flags": 0},
                        ]
                    },
                    {
                        "spans": [
                            {
                                "text": "30 und 34 keine Kassenleistung",
                                "size": 11.0,
                                "flags": 0,
                            },
                        ]
                    },
                ],
            }
        ]
    }
    headings = detect_headings_from_page_dict(page_dict)
    assert headings == ()
