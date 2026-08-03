"""Text normalization and conservative header/footer cleanup."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence

from clinical_rag.models import ExtractedPage, NormalizedPage

logger = logging.getLogger(__name__)

NORMALIZATION_VERSION = "1.1.0"

_HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\n(\w)")
_MULTISPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_NUMBERED_SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,4})\.?\s+([A-Za-zÄÖÜäöüß].+)$")
_FALSE_SECTION_RE = re.compile(
    r"(?:\d+\s*(?:Frauen|Patienten|Studien)|keine Kassenleistung|Konfidenzintervall|"
    r"randomisiert|Sensitivität|Spezifität|Version\s+\d|"
    r"^\d+\s+(?:und|bis|bzw|oder)\b)",
    re.IGNORECASE,
)
_NAMED_SECTION_RE = re.compile(
    r"^\s*(?:"
    r"Empfehlung(?:en)?|Hintergrund|Einleitung|Methoden|Ergebnisse|Diskussion|"
    r"Literatur(?:verzeichnis)?|Anhang|Kapitel|Zusammenfassung|Abstract|Abkürzungsverzeichnis"
    r")\b",
    re.IGNORECASE,
)


def normalize_line(text: str) -> str:
    """Normalize a single line for boilerplate comparison."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00ad", "")
    return " ".join(text.split()).strip().lower()


def normalize_text(text: str) -> str:
    """Normalize page/chunk text without changing medical meaning."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")
    text = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)
    text = "\n".join(_MULTISPACE_RE.sub(" ", line).strip() for line in text.split("\n"))
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def detect_boilerplate_lines(
    pages: Sequence[ExtractedPage],
    *,
    min_fraction: float = 0.25,
    max_line_length: int = 140,
) -> set[str]:
    """
    Identify first/last lines repeated across a large fraction of pages.

    Returns normalized line keys that should be removed.
    """
    if not pages:
        return set()

    edge_counter: Counter[str] = Counter()
    eligible_pages = 0

    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        if not lines:
            continue
        eligible_pages += 1
        edge_candidates = lines[:2] + lines[-2:]
        seen_on_page: set[str] = set()
        for line in edge_candidates:
            if len(line) > max_line_length:
                continue
            key = normalize_line(line)
            if not key or key in seen_on_page:
                continue
            seen_on_page.add(key)
            edge_counter[key] += 1

    if eligible_pages == 0:
        return set()

    threshold = max(5, int(min_fraction * eligible_pages))
    boilerplate = {line for line, count in edge_counter.items() if line and count >= threshold}
    logger.info(
        "Detected %d repeated header/footer patterns (threshold=%d/%d pages)",
        len(boilerplate),
        threshold,
        eligible_pages,
    )
    for item in sorted(boilerplate)[:20]:
        logger.info("Removing boilerplate pattern: %s", item)
    return boilerplate


def remove_boilerplate_lines(text: str, boilerplate: Iterable[str]) -> str:
    """Remove lines whose normalized form is in the boilerplate set."""
    blocked = set(boilerplate)
    if not blocked:
        return text
    kept: list[str] = []
    for line in text.splitlines():
        if normalize_line(line) in blocked:
            continue
        kept.append(line)
    return "\n".join(kept)


def _is_usable_section_heading(heading: str) -> bool:
    cleaned = " ".join(heading.split())
    if not cleaned or len(cleaned) > 120:
        return False
    if cleaned.endswith((".", ";", ",", "]")):
        return False
    if _FALSE_SECTION_RE.search(cleaned):
        return False
    numbered = _NUMBERED_SECTION_RE.match(cleaned)
    if numbered:
        title = numbered.group(2)
        if sum(ch.isdigit() for ch in title) > max(2, len(title) // 3):
            return False
        # Reject recommendation/list bullets that start with a lone integer.
        number = numbered.group(1)
        return not ("." not in number and len(title.split()) > 12)
    return bool(_NAMED_SECTION_RE.match(cleaned))


def _choose_section_title(headings: tuple[str, ...], current: str | None) -> str | None:
    """Prefer the first usable numbered/named heading; otherwise keep prior section."""
    for heading in headings:
        if _is_usable_section_heading(heading):
            return " ".join(heading.split())
    return current


def normalize_pages(pages: Sequence[ExtractedPage]) -> list[NormalizedPage]:
    """Clean pages and propagate a conservative active section title."""
    boilerplate = detect_boilerplate_lines(pages)
    normalized_pages: list[NormalizedPage] = []
    current_section: str | None = None

    for page in pages:
        cleaned = remove_boilerplate_lines(page.text, boilerplate)
        text_normalized = normalize_text(cleaned)
        current_section = _choose_section_title(page.headings, current_section)
        normalized_pages.append(
            NormalizedPage(
                document_id=page.document_id,
                source_title=page.source_title,
                source_url=page.source_url,
                page_number=page.page_number,
                text_original=page.text,
                text_normalized=text_normalized,
                section_title=current_section,
                headings=page.headings,
            )
        )

    nonempty = sum(1 for page in normalized_pages if page.text_normalized.strip())
    logger.info(
        "Normalized %d pages (%d non-empty) normalization_version=%s",
        len(normalized_pages),
        nonempty,
        NORMALIZATION_VERSION,
    )
    return normalized_pages
