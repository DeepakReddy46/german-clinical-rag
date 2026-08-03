"""Optional BM25 lexical retrieval over normalized German chunk text."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from clinical_rag.models import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[0-9a-zäöüß]+", re.IGNORECASE)

_BM25_CACHE: dict[str, BM25ChunkIndex] = {}


def tokenize_german(text: str) -> list[str]:
    """Lowercase NFC tokenization that keeps German umlauts and ß."""
    normalized = unicodedata.normalize("NFC", text or "").lower().replace("\u00ad", "")
    return [token for token in _TOKEN_RE.findall(normalized) if len(token) >= 2]


def load_chunks_jsonl(path: str | Path) -> list[Chunk]:
    """Load chunk records written by the extraction/chunking pipeline."""
    chunks: list[Chunk] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            chunks.append(
                Chunk(
                    chunk_id=str(raw["chunk_id"]),
                    document_id=str(raw["document_id"]),
                    source_title=str(raw.get("source_title") or ""),
                    source_url=str(raw.get("source_url") or ""),
                    section_title=raw.get("section_title"),
                    page_start=int(raw["page_start"]),
                    page_end=int(raw["page_end"]),
                    text=str(raw["text"]),
                    token_count=int(raw.get("token_count") or 0),
                )
            )
            if not chunks[-1].chunk_id:
                raise ValueError(f"Missing chunk_id at {path}:{line_no}")
    if not chunks:
        raise ValueError(f"No chunks found in {path}")
    return chunks


@dataclass
class BM25ChunkIndex:
    """In-memory BM25 index keyed by chunk_id."""

    chunks: tuple[Chunk, ...]
    tokenized_corpus: tuple[tuple[str, ...], ...]
    bm25: BM25Okapi
    source_path: str

    def search(self, query: str, *, limit: int = 20) -> list[RetrievedChunk]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        tokens = tokenize_german(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda item: (-float(item[1]), self.chunks[item[0]].chunk_id),
        )
        hits: list[RetrievedChunk] = []
        for rank, (index, score) in enumerate(ranked[:limit], start=1):
            hits.append(
                RetrievedChunk(
                    chunk=self.chunks[index],
                    rank=rank,
                    lexical_score=float(score),
                )
            )
        return hits


def build_bm25_index(chunks: Sequence[Chunk], *, source_path: str = "") -> BM25ChunkIndex:
    """Build BM25Okapi over chunk body text."""
    chunk_tuple = tuple(chunks)
    tokenized = tuple(tuple(tokenize_german(chunk.text)) for chunk in chunk_tuple)
    if not any(tokenized):
        raise ValueError("Cannot build BM25 index: all chunk texts tokenized to empty")
    bm25 = BM25Okapi([list(tokens) for tokens in tokenized])
    return BM25ChunkIndex(
        chunks=chunk_tuple,
        tokenized_corpus=tokenized,
        bm25=bm25,
        source_path=source_path,
    )


def get_bm25_index(chunks_path: str | Path) -> BM25ChunkIndex:
    """Load or reuse a cached BM25 index for a chunks.jsonl path."""
    path = Path(chunks_path).resolve()
    key = str(path)
    cached = _BM25_CACHE.get(key)
    if cached is not None:
        return cached
    if not path.exists():
        raise FileNotFoundError(
            f"BM25 corpus missing: {path}. Rebuild chunks with the index pipeline."
        )
    chunks = load_chunks_jsonl(path)
    index = build_bm25_index(chunks, source_path=key)
    _BM25_CACHE[key] = index
    logger.info("Built BM25 index over %d chunks from %s", len(chunks), path)
    return index


def clear_bm25_cache() -> None:
    _BM25_CACHE.clear()
