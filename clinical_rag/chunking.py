"""Section-aware chunking with E5-aware budgets, exact overlap, and page-unit provenance."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from transformers import AutoTokenizer

from clinical_rag.config import AppConfig, load_config
from clinical_rag.embeddings import apply_e5_prefix
from clinical_rag.models import Chunk, NormalizedPage

logger = logging.getLogger(__name__)

CHUNKING_VERSION = "1.2.0"
E5_MODEL_MAX_TOKENS = 512

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ0-9])")
_TOKENIZER = None
_TOKENIZER_NAME: str | None = None
_TOKENIZER_LOCAL_ONLY: bool | None = None


@dataclass(frozen=True)
class TextUnit:
    """Atomic text unit with precise page ownership."""

    document_id: str
    source_title: str
    source_url: str
    section_title: str | None
    page_number: int
    text: str


def get_token_counter(
    model_name: str = "intfloat/multilingual-e5-base",
    *,
    local_files_only: bool = False,
):
    """Return a cached tokenizer used for chunk token accounting."""
    global _TOKENIZER, _TOKENIZER_NAME, _TOKENIZER_LOCAL_ONLY
    offline_env = (
        os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    )
    local_files_only = bool(local_files_only or offline_env)
    if (
        _TOKENIZER is not None
        and _TOKENIZER_NAME == model_name
        and (_TOKENIZER_LOCAL_ONLY or not local_files_only)
    ):
        # Reuse a previously loaded tokenizer; never downgrade offline → online.
        return _TOKENIZER
    _TOKENIZER = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )
    _TOKENIZER_NAME = model_name
    _TOKENIZER_LOCAL_ONLY = local_files_only
    return _TOKENIZER


def count_tokens(
    text: str,
    model_name: str = "intfloat/multilingual-e5-base",
    *,
    add_special_tokens: bool = False,
) -> int:
    tokenizer = get_token_counter(model_name)
    return len(tokenizer.encode(text, add_special_tokens=add_special_tokens))


def stable_chunk_id(
    *,
    document_id: str,
    page_start: int,
    page_end: int,
    section_title: str | None,
    text: str,
) -> str:
    """Deterministic ID from provenance + text only (no ordinal index)."""
    payload = "|".join(
        [
            document_id,
            str(page_start),
            str(page_end),
            section_title or "",
            text,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def format_passage_for_embedding(
    chunk: Chunk,
    *,
    include_section: bool = True,
) -> str:
    """Build the contextual passage body (caller adds the E5 `passage:` prefix)."""
    page_range = (
        str(chunk.page_start)
        if chunk.page_start == chunk.page_end
        else f"{chunk.page_start}-{chunk.page_end}"
    )
    section = chunk.section_title or "Unbekannt"
    lines = [f"Dokument: {chunk.source_title}"]
    if include_section:
        lines.append(f"Abschnitt: {section}")
    lines.append(f"Seiten: {page_range}")
    lines.append(chunk.text)
    return "\n".join(lines)


def contextualized_passage_token_count(
    chunk: Chunk,
    *,
    model_name: str = "intfloat/multilingual-e5-base",
    include_section: bool = True,
) -> int:
    """Count tokens of the full E5 input including special tokens."""
    body = format_passage_for_embedding(chunk, include_section=include_section)
    prefixed = apply_e5_prefix(body, "passage")
    return count_tokens(prefixed, model_name, add_special_tokens=True)


def metadata_token_overhead(
    *,
    source_title: str,
    section_title: str | None,
    page_start: int,
    page_end: int,
    model_name: str,
    include_section: bool = True,
) -> int:
    """Tokens consumed by prefix + metadata lines + specials (empty body)."""
    stub = Chunk(
        chunk_id="stub",
        document_id="stub",
        source_title=source_title,
        source_url="",
        section_title=section_title,
        page_start=page_start,
        page_end=page_end,
        text="",
        token_count=0,
    )
    return contextualized_passage_token_count(
        stub,
        model_name=model_name,
        include_section=include_section,
    )


def body_token_budget(
    *,
    source_title: str,
    section_title: str | None,
    page_start: int,
    page_end: int,
    model_name: str,
    model_max_tokens: int,
    include_section: bool = True,
    safety_margin: int = 16,
) -> int:
    """Max body tokens so contextualized E5 input stays within model_max_tokens."""
    overhead = metadata_token_overhead(
        source_title=source_title,
        section_title=section_title,
        page_start=page_start,
        page_end=page_end,
        model_name=model_name,
        include_section=include_section,
    )
    budget = model_max_tokens - overhead - safety_margin
    if budget < 64:
        raise RuntimeError(
            f"Body token budget too small ({budget}). "
            f"model_max={model_max_tokens} overhead={overhead}"
        )
    return budget


def _split_paragraphs(text: str) -> list[str]:
    parts = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if parts:
        return parts
    compact = text.strip()
    return [compact] if compact else []


def _split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def pages_to_units(pages: Sequence[NormalizedPage]) -> list[TextUnit]:
    """Convert pages into paragraph units that retain exact page numbers."""
    units: list[TextUnit] = []
    for page in pages:
        text = page.text_normalized.strip()
        if not text:
            continue
        for paragraph in _split_paragraphs(text):
            units.append(
                TextUnit(
                    document_id=page.document_id,
                    source_title=page.source_title,
                    source_url=page.source_url,
                    section_title=page.section_title,
                    page_number=page.page_number,
                    text=paragraph,
                )
            )
    return units


def _token_tail(text: str, *, max_tokens: int, model_name: str) -> str:
    """Return an exact token-tail of ``text`` with at most ``max_tokens`` tokens."""
    if max_tokens <= 0 or not text.strip():
        return ""
    tokenizer = get_token_counter(model_name)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text.strip()
    tail_ids = ids[-max_tokens:]
    return tokenizer.decode(tail_ids, skip_special_tokens=True).strip()


def _hard_split_unit(unit: TextUnit, *, max_body_tokens: int, model_name: str) -> list[TextUnit]:
    """Split an oversized unit by packing sentences, then by hard token windows."""
    pieces: list[TextUnit] = []
    buffer: list[str] = []
    buffer_tokens = 0

    def flush_buffer() -> None:
        nonlocal buffer, buffer_tokens
        if not buffer:
            return
        text = " ".join(buffer).strip()
        if text:
            pieces.append(
                TextUnit(
                    document_id=unit.document_id,
                    source_title=unit.source_title,
                    source_url=unit.source_url,
                    section_title=unit.section_title,
                    page_number=unit.page_number,
                    text=text,
                )
            )
        buffer = []
        buffer_tokens = 0

    def append_token_windows(text: str) -> None:
        tokenizer = get_token_counter(model_name)
        ids = tokenizer.encode(text, add_special_tokens=False)
        for start in range(0, len(ids), max_body_tokens):
            piece_ids = ids[start : start + max_body_tokens]
            piece = tokenizer.decode(piece_ids, skip_special_tokens=True).strip()
            if piece:
                pieces.append(
                    TextUnit(
                        document_id=unit.document_id,
                        source_title=unit.source_title,
                        source_url=unit.source_url,
                        section_title=unit.section_title,
                        page_number=unit.page_number,
                        text=piece,
                    )
                )

    for sentence in _split_sentences(unit.text):
        sent_tokens = count_tokens(sentence, model_name)
        if sent_tokens > max_body_tokens:
            flush_buffer()
            append_token_windows(sentence)
            continue
        if buffer and buffer_tokens + sent_tokens > max_body_tokens:
            flush_buffer()
        buffer.append(sentence)
        buffer_tokens += sent_tokens

    flush_buffer()
    return pieces


def _sections_compatible(left: str | None, right: str | None) -> bool:
    return (left or "") == (right or "")


def _build_overlap_carry(
    member_units: Sequence[TextUnit],
    *,
    overlap_tokens: int,
    model_name: str,
) -> list[TextUnit]:
    """
    Build overlap carry as real TextUnits (never orphan text).

    Walks units from the end of the emitted window and keeps enough trailing
    tokens to satisfy ``overlap_tokens``, truncating only the earliest unit
    while preserving its page/section provenance.
    """
    if overlap_tokens <= 0 or not member_units:
        return []

    collected_rev: list[TextUnit] = []
    token_sum = 0
    for unit in reversed(list(member_units)):
        unit_tokens = count_tokens(unit.text, model_name)
        if unit_tokens <= 0:
            continue
        if token_sum + unit_tokens <= overlap_tokens:
            collected_rev.append(unit)
            token_sum += unit_tokens
            if token_sum >= overlap_tokens:
                break
            continue

        need = max(1, overlap_tokens - token_sum)
        tail = _token_tail(unit.text, max_tokens=need, model_name=model_name)
        if tail:
            collected_rev.append(
                TextUnit(
                    document_id=unit.document_id,
                    source_title=unit.source_title,
                    source_url=unit.source_url,
                    section_title=unit.section_title,
                    page_number=unit.page_number,
                    text=tail,
                )
            )
        break

    return list(reversed(collected_rev))


def _pack_units(
    units: Sequence[TextUnit],
    *,
    target_tokens: int,
    overlap_tokens: int,
    model_name: str,
    model_max_tokens: int,
    include_section: bool,
) -> list[tuple[str, list[TextUnit]]]:
    """
    Pack units into windows with provenance-complete overlap.

    Overlap is carried as TextUnits (page/section preserved). Windows never
    mix distinct section titles. Overlap-only windows are never emitted.
    """
    if not units:
        return []

    packed: list[tuple[str, list[TextUnit]]] = []
    overlap_carry: list[TextUnit] = []
    current_units: list[TextUnit] = []

    def member_units() -> list[TextUnit]:
        return list(overlap_carry) + list(current_units)

    def current_text(members: Sequence[TextUnit] | None = None) -> str:
        units_for_text = list(members) if members is not None else member_units()
        return "\n\n".join(unit.text for unit in units_for_text).strip()

    def pages_for(members: Sequence[TextUnit]) -> tuple[int, int]:
        pages = [unit.page_number for unit in members]
        return min(pages), max(pages)

    def hard_budget_for(
        members: Sequence[TextUnit],
        *,
        fallback: TextUnit,
    ) -> int:
        sample = members[0] if members else fallback
        page_start, page_end = (
            pages_for(members) if members else (fallback.page_number, fallback.page_number)
        )
        return body_token_budget(
            source_title=sample.source_title,
            section_title=sample.section_title,
            page_start=page_start,
            page_end=page_end,
            model_name=model_name,
            model_max_tokens=model_max_tokens,
            include_section=include_section,
            safety_margin=16,
        )

    def contextualized_ok(text: str, members: Sequence[TextUnit]) -> bool:
        page_start, page_end = pages_for(members)
        first = members[0]
        stub = Chunk(
            chunk_id="tmp",
            document_id=first.document_id,
            source_title=first.source_title,
            source_url=first.source_url,
            section_title=first.section_title,
            page_start=page_start,
            page_end=page_end,
            text=text,
            token_count=count_tokens(text, model_name),
        )
        return (
            contextualized_passage_token_count(
                stub,
                model_name=model_name,
                include_section=include_section,
            )
            <= model_max_tokens
        )

    def clear_overlap() -> None:
        nonlocal overlap_carry
        overlap_carry = []

    def flush() -> None:
        nonlocal overlap_carry, current_units
        if not current_units:
            # Never emit overlap-only windows.
            return
        members = member_units()
        text = current_text(members)
        if not text.strip():
            current_units = []
            clear_overlap()
            return
        if not contextualized_ok(text, members) and overlap_carry:
            clear_overlap()
            members = member_units()
            text = current_text(members)
        if not contextualized_ok(text, members):
            raise RuntimeError(
                f"Unable to flush chunk within model_max_tokens for pages {pages_for(members)}"
            )
        packed.append((text, list(members)))
        overlap_carry = _build_overlap_carry(
            members,
            overlap_tokens=overlap_tokens,
            model_name=model_name,
        )
        current_units = []

    def emit_piece(piece: TextUnit) -> None:
        nonlocal overlap_carry, current_units
        # Hard-split pieces start clean to avoid metadata blow-ups.
        clear_overlap()
        current_units = [piece]
        text = piece.text
        tokenizer = get_token_counter(model_name)
        while not contextualized_ok(text, current_units):
            ids = tokenizer.encode(piece.text, add_special_tokens=False)
            if len(ids) <= 32:
                raise RuntimeError(
                    f"Cannot fit hard-split piece within {model_max_tokens} tokens "
                    f"on page {piece.page_number}"
                )
            piece = TextUnit(
                document_id=piece.document_id,
                source_title=piece.source_title,
                source_url=piece.source_url,
                section_title=piece.section_title,
                page_number=piece.page_number,
                text=tokenizer.decode(
                    ids[: max(32, len(ids) // 2)],
                    skip_special_tokens=True,
                ).strip(),
            )
            current_units = [piece]
            text = piece.text
        packed.append((text, [piece]))
        overlap_carry = _build_overlap_carry(
            [piece],
            overlap_tokens=overlap_tokens,
            model_name=model_name,
        )
        current_units = []

    for unit in units:
        # Section-boundary packing: never mix distinct sections in one chunk.
        if current_units and not _sections_compatible(
            current_units[0].section_title, unit.section_title
        ):
            flush()
        if overlap_carry and not _sections_compatible(
            overlap_carry[-1].section_title, unit.section_title
        ):
            clear_overlap()

        trial_members = member_units() + [unit]
        hard_budget = hard_budget_for(trial_members, fallback=unit)
        unit_tokens = count_tokens(unit.text, model_name)
        if unit_tokens > hard_budget_for([unit], fallback=unit):
            flush()
            if overlap_carry and not _sections_compatible(
                overlap_carry[-1].section_title, unit.section_title
            ):
                clear_overlap()
            piece_budget = hard_budget_for([unit], fallback=unit)
            for piece in _hard_split_unit(
                unit,
                max_body_tokens=piece_budget,
                model_name=model_name,
            ):
                emit_piece(piece)
            continue

        trial_body = current_text(trial_members)
        trial_body_tokens = count_tokens(trial_body, model_name)
        soft_target = min(target_tokens, hard_budget)

        if current_units and trial_body_tokens > soft_target:
            flush()
            if overlap_carry and not _sections_compatible(
                overlap_carry[-1].section_title, unit.section_title
            ):
                clear_overlap()
            trial_members = member_units() + [unit]
            trial_body = current_text(trial_members)
            trial_body_tokens = count_tokens(trial_body, model_name)
            hard_budget = hard_budget_for(trial_members, fallback=unit)
            if trial_body_tokens > hard_budget or not contextualized_ok(trial_body, trial_members):
                clear_overlap()
                trial_members = [unit]
                trial_body = unit.text
                trial_body_tokens = count_tokens(trial_body, model_name)
                hard_budget = hard_budget_for(trial_members, fallback=unit)

        if trial_body_tokens > hard_budget or not contextualized_ok(trial_body, trial_members):
            if overlap_carry:
                clear_overlap()
                trial_members = member_units() + [unit]
                trial_body = current_text(trial_members)
                trial_body_tokens = count_tokens(trial_body, model_name)
                hard_budget = hard_budget_for(trial_members, fallback=unit)
            if trial_body_tokens > hard_budget or not contextualized_ok(trial_body, trial_members):
                piece_budget = hard_budget_for([unit], fallback=unit)
                for piece in _hard_split_unit(
                    unit,
                    max_body_tokens=piece_budget,
                    model_name=model_name,
                ):
                    emit_piece(piece)
                continue

        current_units.append(unit)

    flush()
    return packed


def build_chunks(
    pages: Sequence[NormalizedPage],
    config: AppConfig | str | dict[str, Any] | None = None,
) -> list[Chunk]:
    """Create deterministic section-aware chunks with E5-safe budgets."""
    if config is None:
        chunk_cfg = {
            "target_tokens": 400,
            "overlap_tokens": 80,
            "min_tokens": 40,
            "max_tokens": 470,
            "model_max_tokens": E5_MODEL_MAX_TOKENS,
            "include_section_in_embedding": True,
        }
        model_name = "intfloat/multilingual-e5-base"
    elif isinstance(config, dict):
        chunk_cfg = config
        model_name = str(config.get("model_name", "intfloat/multilingual-e5-base"))
    else:
        if not isinstance(config, AppConfig):
            config = load_config(config)
        chunk_cfg = config.chunking
        model_name = config.embedding["model_name"]

    target = int(chunk_cfg["target_tokens"])
    overlap = int(chunk_cfg["overlap_tokens"])
    min_tokens = int(chunk_cfg["min_tokens"])
    max_tokens = int(chunk_cfg["max_tokens"])
    model_max_tokens = int(chunk_cfg.get("model_max_tokens", E5_MODEL_MAX_TOKENS))
    include_section = bool(chunk_cfg.get("include_section_in_embedding", True))

    get_token_counter(model_name)
    units = pages_to_units(pages)
    packed = _pack_units(
        units,
        target_tokens=target,
        overlap_tokens=overlap,
        model_name=model_name,
        model_max_tokens=model_max_tokens,
        include_section=include_section,
    )

    chunks: list[Chunk] = []
    seen_texts: set[str] = set()
    for text, member_units in packed:
        body_tokens = count_tokens(text, model_name)
        if body_tokens < max(16, min_tokens // 4):
            logger.debug("Skipping tiny chunk scrap (%d tokens)", body_tokens)
            continue
        if text in seen_texts:
            logger.debug("Skipping duplicate chunk text (%d tokens)", body_tokens)
            continue
        page_start = min(unit.page_number for unit in member_units)
        page_end = max(unit.page_number for unit in member_units)
        first = member_units[0]
        chunk = Chunk(
            chunk_id=stable_chunk_id(
                document_id=first.document_id,
                page_start=page_start,
                page_end=page_end,
                section_title=first.section_title,
                text=text,
            ),
            document_id=first.document_id,
            source_title=first.source_title,
            source_url=first.source_url,
            section_title=first.section_title,
            page_start=page_start,
            page_end=page_end,
            text=text,
            token_count=body_tokens,
        )
        # Final hard guarantee: contextualized passage fits the model window.
        ctx_tokens = contextualized_passage_token_count(
            chunk,
            model_name=model_name,
            include_section=include_section,
        )
        if ctx_tokens > model_max_tokens:
            raise RuntimeError(
                f"Contextualized passage exceeds model max "
                f"({ctx_tokens} > {model_max_tokens}) for pages {page_start}-{page_end}"
            )
        if body_tokens > max_tokens:
            logger.warning(
                "Chunk body above soft max_tokens (%d > %d) pages=%s-%s",
                body_tokens,
                max_tokens,
                page_start,
                page_end,
            )
        chunks.append(chunk)
        seen_texts.add(text)

    validate_chunks(
        chunks,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        model_name=model_name,
        model_max_tokens=model_max_tokens,
        include_section=include_section,
    )
    logger.info(
        "Built %d chunks (chunking_version=%s target=%d overlap=%d model_max=%d)",
        len(chunks),
        CHUNKING_VERSION,
        target,
        overlap,
        model_max_tokens,
    )
    return chunks


def validate_chunks(
    chunks: Sequence[Chunk],
    *,
    min_tokens: int,
    max_tokens: int,
    model_name: str = "intfloat/multilingual-e5-base",
    model_max_tokens: int = E5_MODEL_MAX_TOKENS,
    include_section: bool = True,
) -> None:
    """Validate chunk invariants required before indexing."""
    if not chunks:
        raise RuntimeError("Chunk validation failed: zero chunks produced")

    seen_ids: set[str] = set()
    seen_content: set[tuple[str, int, int, str]] = set()
    seen_texts: set[str] = set()
    for chunk in chunks:
        if not chunk.text.strip():
            raise RuntimeError(f"Empty chunk text for id={chunk.chunk_id}")
        if chunk.chunk_id in seen_ids:
            raise RuntimeError(f"Duplicate chunk_id={chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)

        if chunk.text in seen_texts:
            raise RuntimeError(
                f"Duplicate chunk text for id={chunk.chunk_id} "
                f"pages={chunk.page_start}-{chunk.page_end}"
            )
        seen_texts.add(chunk.text)

        content_key = (
            chunk.document_id,
            chunk.page_start,
            chunk.page_end,
            chunk.text,
        )
        if content_key in seen_content:
            raise RuntimeError(
                f"Duplicate chunk content/provenance for id={chunk.chunk_id} "
                f"pages={chunk.page_start}-{chunk.page_end}"
            )
        seen_content.add(content_key)

        if chunk.page_start <= 0 or chunk.page_end <= 0:
            raise RuntimeError(f"Invalid page metadata for chunk_id={chunk.chunk_id}")
        if chunk.page_start > chunk.page_end:
            raise RuntimeError(f"page_start > page_end for chunk_id={chunk.chunk_id}")
        if chunk.page_end - chunk.page_start > 2:
            logger.warning(
                "Wide page span (%s-%s) for chunk_id=%s",
                chunk.page_start,
                chunk.page_end,
                chunk.chunk_id,
            )
        if not chunk.document_id or not chunk.source_title:
            raise RuntimeError(f"Missing provenance for chunk_id={chunk.chunk_id}")

        ctx_tokens = contextualized_passage_token_count(
            chunk,
            model_name=model_name,
            include_section=include_section,
        )
        if ctx_tokens > model_max_tokens:
            raise RuntimeError(
                f"Contextualized passage exceeds {model_max_tokens} tokens "
                f"({ctx_tokens}) for chunk_id={chunk.chunk_id}"
            )
        if chunk.token_count < min_tokens:
            logger.warning(
                "Chunk below min_tokens (%d < %d): id=%s pages=%s-%s",
                chunk.token_count,
                min_tokens,
                chunk.chunk_id,
                chunk.page_start,
                chunk.page_end,
            )


def chunk_stats(
    chunks: Sequence[Chunk], *, model_name: str = "intfloat/multilingual-e5-base"
) -> dict[str, Any]:
    """Summary statistics for logs and artifacts."""
    token_counts = [chunk.token_count for chunk in chunks]
    ctx_counts = [
        contextualized_passage_token_count(chunk, model_name=model_name) for chunk in chunks
    ]
    sections = {chunk.section_title or "" for chunk in chunks}
    multipage = sum(1 for chunk in chunks if chunk.page_end > chunk.page_start)
    return {
        "chunking_version": CHUNKING_VERSION,
        "chunk_count": len(chunks),
        "unique_sections": len(sections),
        "token_count_min": min(token_counts) if token_counts else 0,
        "token_count_max": max(token_counts) if token_counts else 0,
        "token_count_mean": round(sum(token_counts) / len(token_counts), 2) if token_counts else 0,
        "contextualized_token_max": max(ctx_counts) if ctx_counts else 0,
        "contextualized_over_512": sum(1 for value in ctx_counts if value > E5_MODEL_MAX_TOKENS),
        "multipage_chunks": multipage,
        "pages_min": min(chunk.page_start for chunk in chunks) if chunks else 0,
        "pages_max": max(chunk.page_end for chunk in chunks) if chunks else 0,
    }
