"""Page-aware PDF extraction with provenance and quality diagnostics."""

from __future__ import annotations

import logging
import re
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import fitz

from clinical_rag.config import AppConfig, load_config
from clinical_rag.models import ExtractedPage

logger = logging.getLogger(__name__)

EXTRACTION_VERSION = "1.1.0"

_NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,4})\.?\s+([A-Za-zÄÖÜäöüß].{2,120})$")
_NAMED_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"Empfehlung(?:en)?|Hintergrund|Einleitung|Methoden|Ergebnisse|Diskussion|"
    r"Literatur(?:verzeichnis)?|Anhang|Kapitel|Zusammenfassung|Abstract|Abkürzungsverzeichnis"
    r")\b.{0,100}$",
    re.IGNORECASE,
)
_FALSE_HEADING_RE = re.compile(
    r"(?:\d+\s*(?:Frauen|Patienten|Studien)|keine Kassenleistung|Konfidenzintervall|"
    r"randomisiert|Sensitivität|Spezifität|Version\s+\d|"
    r"^\d+\s+(?:und|bis|bzw|oder)\b)",
    re.IGNORECASE,
)


def _is_bold(flags: int) -> bool:
    return bool(flags & 2**4)


def _is_valid_heading(text: str, *, numbered: bool, named: bool) -> bool:
    cleaned = " ".join(text.split())
    if not cleaned or len(cleaned) > 120:
        return False
    if cleaned.endswith((".", ";", ",")):
        return False
    if _FALSE_HEADING_RE.search(cleaned):
        return False
    if numbered:
        match = _NUMBERED_HEADING_RE.match(cleaned)
        if not match:
            return False
        title = match.group(2)
        # Reject numeric/table scraps masquerading as headings.
        return not sum(ch.isdigit() for ch in title) > max(2, len(title) // 3)
    if named:
        return bool(_NAMED_HEADING_RE.match(cleaned))
    return False


def detect_headings_from_page_dict(page_dict: dict[str, Any]) -> tuple[str, ...]:
    """Detect section headings using numbered/named patterns with font cues."""
    sizes: list[float] = []
    span_rows: list[tuple[float, bool, str]] = []

    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            parts: list[str] = []
            line_size = 0.0
            line_bold = False
            for span in line.get("spans", []):
                text = (span.get("text") or "").strip()
                if not text:
                    continue
                size = float(span.get("size") or 0.0)
                bold = _is_bold(int(span.get("flags") or 0))
                parts.append(text)
                line_size = max(line_size, size)
                line_bold = line_bold or bold
                if size > 0:
                    sizes.append(size)
            if not parts:
                continue
            span_rows.append((line_size, line_bold, " ".join(parts)))

    if not span_rows:
        return ()

    headings: list[str] = []
    seen: set[str] = set()
    for _size, _bold, text in span_rows:
        cleaned = " ".join(text.split())
        numbered = bool(_NUMBERED_HEADING_RE.match(cleaned))
        named = bool(_NAMED_HEADING_RE.match(cleaned))
        if not _is_valid_heading(cleaned, numbered=numbered, named=named):
            continue
        if cleaned not in seen:
            headings.append(cleaned)
            seen.add(cleaned)
    return tuple(headings)


def extract_pages(
    config: AppConfig | str | Path = "configs/default.yaml",
    *,
    pdf_path: Path | None = None,
) -> list[ExtractedPage]:
    """Extract every PDF page separately with 1-based page numbers."""
    if not isinstance(config, AppConfig):
        config = load_config(config)

    path = Path(pdf_path or config.corpus["local_path"])
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}. Run scripts/download_assets.py first.")

    pages: list[ExtractedPage] = []
    with fitz.open(path) as document:
        for index in range(document.page_count):
            page = document.load_page(index)
            text = page.get_text("text") or ""
            page_dict = page.get_text("dict")
            headings = detect_headings_from_page_dict(page_dict)
            pages.append(
                ExtractedPage(
                    document_id=config.corpus["document_id"],
                    source_title=config.corpus["title"],
                    source_url=config.corpus["source_url"],
                    page_number=index + 1,
                    text=text,
                    headings=headings,
                )
            )

    if not pages:
        raise RuntimeError(f"No pages extracted from {path}")

    logger.info(
        "Extracted %d pages from %s (extraction_version=%s)",
        len(pages),
        path,
        EXTRACTION_VERSION,
    )
    return pages


def extraction_quality_report(pages: Sequence[ExtractedPage]) -> dict[str, Any]:
    """Summarize extraction quality for inspection logs."""
    char_counts = [len(page.text.strip()) for page in pages]
    empty_pages = [
        page.page_number for page, count in zip(pages, char_counts, strict=True) if count == 0
    ]
    nonzero = [count for count in char_counts if count > 0]
    median_chars = statistics.median(nonzero) if nonzero else 0
    threshold = max(40, int(0.15 * float(median_chars))) if median_chars else 40
    suspicious = [
        {"page": page.page_number, "chars": count}
        for page, count in zip(pages, char_counts, strict=True)
        if 0 < count < threshold
    ]

    samples: list[dict[str, Any]] = []
    sample_indexes = sorted(
        {
            0,
            len(pages) // 4,
            len(pages) // 2,
            (3 * len(pages)) // 4,
            len(pages) - 1,
        }
    )
    for index in sample_indexes:
        if index < 0 or index >= len(pages):
            continue
        page = pages[index]
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        samples.append(
            {
                "page": page.page_number,
                "first_line": lines[0] if lines else "",
                "last_line": lines[-1] if lines else "",
                "heading_count": len(page.headings),
            }
        )

    return {
        "extraction_version": EXTRACTION_VERSION,
        "page_count": len(pages),
        "empty_pages": empty_pages,
        "empty_page_count": len(empty_pages),
        "total_characters": sum(char_counts),
        "median_characters_per_page": median_chars,
        "suspicious_low_text_pages": suspicious,
        "sampled_page_lines": samples,
    }
