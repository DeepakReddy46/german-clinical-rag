"""Vector store unit tests."""

from __future__ import annotations

import numpy as np
import pytest

from clinical_rag.models import Chunk
from clinical_rag.vector_store import (
    assert_fingerprint_matches,
    build_index,
    load_fingerprint,
    search,
)


def _chunk(chunk_id: str, text: str, page: int) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="awmf-015-027ol",
        source_title="S3-Leitlinie",
        source_url="https://example.test/guideline.pdf",
        section_title="Screening",
        page_start=page,
        page_end=page,
        text=text,
        token_count=10,
    )


def _fingerprint(**overrides):
    base = {
        "corpus_sha256": "abc",
        "extraction_version": "1.1.0",
        "normalization_version": "1.1.0",
        "chunking_version": "1.1.0",
        "chunking": {"target_tokens": 400, "model_max_tokens": 512},
        "embedding_model": "test",
        "embedding_revision": "test@deadbeef",
        "collection": "clinical_guideline_chunks",
        "vector_size": 3,
        "chunk_count": 2,
    }
    base.update(overrides)
    return base


def test_build_index_and_search_roundtrip(tmp_path):
    chunks = [
        _chunk("a1", "Ko-Testung alle drei Jahre ab 35 Jahren.", 80),
        _chunk("b2", "HPV-Impfung ist ein Praeventionsangebot.", 20),
    ]
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    fingerprint = _fingerprint()
    saved = build_index(
        chunks,
        vectors,
        store_path=tmp_path / "qdrant",
        collection_name="clinical_guideline_chunks",
        fingerprint=fingerprint,
        recreate=True,
    )
    assert saved["point_count"] == 2
    assert (tmp_path / "qdrant" / "index_fingerprint.json").exists()

    hits = search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        store_path=tmp_path / "qdrant",
        collection_name="clinical_guideline_chunks",
        limit=1,
        expected_fingerprint=fingerprint,
    )
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == "a1"
    assert "Ko-Testung" in hits[0].chunk.text
    assert hits[0].chunk.page_start == 80


def test_search_rejects_fingerprint_mismatch(tmp_path):
    chunks = [_chunk("a1", "Ko-Testung alle drei Jahre ab 35 Jahren.", 80)]
    vectors = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    fingerprint = _fingerprint(chunk_count=1, vector_size=3)
    build_index(
        chunks,
        vectors,
        store_path=tmp_path / "qdrant",
        collection_name="clinical_guideline_chunks",
        fingerprint=fingerprint,
        recreate=True,
    )
    stale = _fingerprint(chunk_count=1, vector_size=3, chunking_version="0.0.0")
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        search(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            store_path=tmp_path / "qdrant",
            collection_name="clinical_guideline_chunks",
            limit=1,
            expected_fingerprint=stale,
        )


def test_build_index_recreate_replaces_points(tmp_path):
    store = tmp_path / "qdrant"
    fingerprint = _fingerprint(chunk_count=2, vector_size=3)
    build_index(
        [
            _chunk("a1", "Ko-Testung alle drei Jahre ab 35 Jahren.", 80),
            _chunk("b2", "HPV-Impfung ist ein Praeventionsangebot.", 20),
        ],
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        store_path=store,
        collection_name="clinical_guideline_chunks",
        fingerprint=fingerprint,
        recreate=True,
    )
    saved = build_index(
        [_chunk("a1", "Ko-Testung alle drei Jahre ab 35 Jahren.", 80)],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        store_path=store,
        collection_name="clinical_guideline_chunks",
        fingerprint=_fingerprint(chunk_count=1, vector_size=3),
        recreate=True,
    )
    assert saved["point_count"] == 1


def test_assert_fingerprint_matches_loaded_file(tmp_path):
    fingerprint = _fingerprint()
    build_index(
        [_chunk("a1", "text", 1)],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        store_path=tmp_path / "qdrant",
        collection_name="clinical_guideline_chunks",
        fingerprint=fingerprint,
        recreate=True,
    )
    loaded = load_fingerprint(tmp_path / "qdrant")
    assert loaded is not None
    assert_fingerprint_matches(tmp_path / "qdrant", fingerprint)
